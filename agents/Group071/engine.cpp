// GraphSAGE + MCTS Hex engine (CPU only).
//
// Port of the Python research code in rl/: the Shannon node-switching graph
// (with dead / captured cell pruning) that the network was trained on, the
// network forward pass, and a PUCT tree search with time management.
//
// Protocol: see docs/GAME.md ("Message format"). Extra debug commands:
//   DBG;h1,h2,...;       print graph + network output for a move history
//   SEARCH;h1,...;ms;    search a history for ms milliseconds, print result
//
// Build: g++ -O3 -march=x86-64-v3 -fopenmp -std=c++17 -o engine engine.cpp
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <queue>
#include <random>
#include <thread>
#include <sstream>
#include <string>
#include <vector>
#include "opening.h"
#include "opening_reply.h"
#include "opening_book.h"
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;
static constexpr int SIZE = 11, CELLS = SIZE * SIZE, NV = CELLS + 2;
static constexpr int RED = 0, BLUE = 1;

// ---------------------------------------------------------------- bitset
struct B128 {
  uint64_t w[2] = {0, 0};
  inline bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1; }
  inline void set(int i) { w[i >> 6] |= 1ull << (i & 63); }
  inline void reset(int i) { w[i >> 6] &= ~(1ull << (i & 63)); }
  inline int count() const { return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]); }
  inline bool any() const { return w[0] | w[1]; }
  inline B128 &operator|=(const B128 &o) { w[0] |= o.w[0]; w[1] |= o.w[1]; return *this; }
  inline B128 operator&(const B128 &o) const { B128 r; r.w[0] = w[0] & o.w[0]; r.w[1] = w[1] & o.w[1]; return r; }
  // ascending list of set bits
  inline int bits(int *out) const {
    int n = 0;
    for (int k = 0; k < 2; k++) {
      uint64_t x = w[k];
      while (x) { out[n++] = k * 64 + __builtin_ctzll(x); x &= x - 1; }
    }
    return n;
  }
};

// ------------------------------------------------------- switching graph
struct State {
  B128 adj[2][NV];
  bool removed[NV];
  int onturn = RED;
  int plies = 0;
  // virtual-connection partners recorded when pruning resolved a pair of cells: an intrusion
  // into one cell must be answered with the other. partner[colour][vertex] = other vertex or -1.
  int8_t partner[2][NV];

  static const State &initial();
  B128 fixTerminal(int terminal);
  B128 apply(int gi, int player, int vertex, bool doRemove);
  B128 makeMove(int vertex, int player, bool doRemove);
  bool same(int v1, int v2) const;
  bool fullyConnected(int vert, int ignore) const;
  void prune(B128 consider);
  void play(int cell);
  int winner() const {
    if (adj[RED][0].test(1)) return RED;
    if (adj[BLUE][0].test(1)) return BLUE;
    return -1;
  }
};

static void edge(B128 *a, int u, int v) { a[u].set(v); a[v].set(u); }

static void initialGraph(B128 *a, int colour) {
  const int n = CELLS, s = SIZE;
  for (int i = 0; i < n; i++) {
    int j = i + 2, row = i / s, col = i % s;
    if (colour == RED) {
      if (i < s) edge(a, j, 0);
      if (row == s - 1) edge(a, j, 1);
      if (col > 0 && s <= i && i <= n - s) edge(a, j, j - 1);
      if (i >= s) {
        edge(a, j, j - s);
        if (col != s - 1) edge(a, j, j + 1 - s);
      }
    } else {
      if (col == 0) edge(a, j, 0);
      if (col == s - 1) edge(a, j, 1);
      if (col > 0) edge(a, j, j - 1);
      if (i >= s) {
        if (col != s - 1 && col != 0) edge(a, j, j - s);
        if (col != s - 1) edge(a, j, j + 1 - s);
      }
    }
  }
}

const State &State::initial() {
  static State s = [] {
    State st;
    initialGraph(st.adj[RED], RED);
    initialGraph(st.adj[BLUE], BLUE);
    for (int i = 0; i < NV; i++) { st.removed[i] = false; st.partner[0][i] = st.partner[1][i] = -1; }
    return st;
  }();
  return s;
}

B128 State::fixTerminal(int terminal) {
  B128 change;
  for (int gi = 0; gi < 2; gi++) {
    B128 *a = adj[gi];
    int nb[NV];
    int n = a[terminal].bits(nb);
    std::vector<std::pair<int, int>> doomed;
    for (int x = 0; x < n; x++)
      for (int y = x + 1; y < n; y++)
        if (a[nb[x]].test(nb[y])) {
          doomed.push_back({nb[x], nb[y]});
          change.set(nb[x]);
          change.set(nb[y]);
        }
    for (auto &p : doomed) { a[p.first].reset(p.second); a[p.second].reset(p.first); }
  }
  return change;
}

B128 State::apply(int gi, int player, int vertex, bool doRemove) {
  B128 *a = adj[gi];
  B128 change;
  if (player == gi) {  // maker's own stone: contract
    int nb[NV];
    int n = a[vertex].bits(nb);
    std::vector<std::pair<int, int>> toAdd;
    int fix = -1;
    for (int x = 0; x < n; x++) {
      int v1 = nb[x];
      if (v1 < 2) fix = v1;
      for (int y = x + 1; y < n; y++) {
        int v2 = nb[y];
        if (v2 < 2) fix = v2;
        if (!(a[v1].test(0) && a[v2].test(0)) && !(a[v1].test(1) && a[v2].test(1)))
          toAdd.push_back({v1, v2});
      }
    }
    for (auto &p : toAdd) { a[p.first].set(p.second); a[p.second].set(p.first); }
    if (fix != -1) change = fixTerminal(fix);
  }
  if (doRemove) change |= a[vertex];
  int nb[NV];
  int n = a[vertex].bits(nb);
  for (int x = 0; x < n; x++) a[nb[x]].reset(vertex);
  a[vertex] = B128();
  removed[vertex] = true;
  return change;
}

B128 State::makeMove(int vertex, int player, bool doRemove) {
  B128 change = apply(RED, player, vertex, doRemove);
  apply(BLUE, player, vertex, doRemove);
  return change;
}

bool State::same(int v1, int v2) const {
  const B128 &n1 = adj[RED][v1], &n2 = adj[RED][v2];
  if (n1.count() != n2.count()) return false;
  B128 x = n1;
  x.reset(v2);
  B128 miss;
  miss.w[0] = x.w[0] & ~n2.w[0];
  miss.w[1] = x.w[1] & ~n2.w[1];
  return !miss.any();
}

bool State::fullyConnected(int vert, int ignore) const {
  const B128 *a = adj[RED];
  int nb[NV];
  B128 m = a[vert];
  m.reset(ignore);
  int n = m.bits(nb);
  for (int x = 0; x < n; x++)
    for (int y = x + 1; y < n; y++)
      if (!a[nb[x]].test(nb[y])) return false;
  return true;
}

void State::prune(B128 consider) {
  B128 *a = adj[RED];
  while (consider.any()) {
    B128 big;
    int verts[NV];
    int nv = consider.bits(verts);
    for (int vi = 0; vi < nv; vi++) {
      int vertex = verts[vi];
      if (removed[vertex] || vertex < 2) continue;
      bool isDead = true, handled = false;
      int nb[NV];
      int n = a[vertex].bits(nb);
      if (n > 0) {
        int first = nb[0];
        int cand[NV + 1];
        int nc = a[first].bits(cand);
        cand[nc++] = first;
        for (int ci = 0; ci < nc; ci++) {
          int v1 = cand[ci];
          if (v1 == vertex || v1 < 2) continue;
          if (same(v1, vertex)) {  // maker-captured pair
            partner[RED][v1] = (int8_t)vertex; partner[RED][vertex] = (int8_t)v1;
            big |= a[v1];
            makeMove(v1, BLUE, false);
            big |= makeMove(vertex, RED, false);
            handled = true;
            break;
          }
        }
      }
      if (handled) continue;
      n = a[vertex].bits(nb);
      for (int x = 0; x < n; x++) {
        int v1 = nb[x];
        for (int y = x + 1; y < n; y++)
          if (isDead && !a[v1].test(nb[y])) isDead = false;
        if (v1 < 2) continue;
        if (fullyConnected(vertex, v1) && fullyConnected(v1, vertex)) {
          big |= a[vertex];
          big |= a[v1];  // breaker-captured pair
          partner[BLUE][v1] = (int8_t)vertex; partner[BLUE][vertex] = (int8_t)v1;
          makeMove(v1, BLUE, false);
          makeMove(vertex, BLUE, false);
          handled = true;
          break;
        }
      }
      if (isDead && !handled) {  // dead cell
        big |= a[vertex];
        makeMove(vertex, BLUE, false);
      }
    }
    consider = big;
  }
}

void State::play(int cell) {
  int vertex = cell + 2;
  if (removed[vertex]) {  // already resolved by pruning: cannot change the graphs
    onturn = 1 - onturn;
    plies++;
    return;
  }
  int player = onturn;
  onturn = 1 - onturn;
  plies++;
  B128 change = makeMove(vertex, player, true);
  prune(change);
}

// ------------------------------------------------------------------ network
struct Sage {
  int in = 0, out = 0;
  std::vector<float> wl, wr, b;  // [in][out]
};
struct Net {
  std::vector<Sage> body, policy, value;
  std::vector<float> l0w, l0b, l1w, l1b;  // value_linear 240->30->1
  bool load(const std::string &path);
};

static bool readFloats(FILE *f, std::vector<float> &v, size_t n) {
  v.resize(n);
  return fread(v.data(), sizeof(float), n, f) == n;
}
static bool readSage(FILE *f, Sage &s, int in, int out) {
  s.in = in; s.out = out;
  return readFloats(f, s.wl, (size_t)in * out) && readFloats(f, s.b, out) && readFloats(f, s.wr, (size_t)in * out);
}

bool Net::load(const std::string &path) {
  FILE *f = fopen(path.c_str(), "rb");
  if (!f) return false;
  uint32_t magic = 0, ver = 0;
  if (fread(&magic, 4, 1, f) != 1 || fread(&ver, 4, 1, f) != 1 || magic != 0x48455841u || ver != 1) { fclose(f); return false; }
  bool ok = true;
  body.resize(15);
  for (int i = 0; i < 15 && ok; i++) ok = readSage(f, body[i], i == 0 ? 3 : 60, 60);
  policy.resize(2);
  ok = ok && readSage(f, policy[0], 60, 60) && readSage(f, policy[1], 60, 1);
  value.resize(2);
  ok = ok && readSage(f, value[0], 60, 60) && readSage(f, value[1], 60, 60);
  ok = ok && readFloats(f, l0w, 240 * 30) && readFloats(f, l0b, 30) && readFloats(f, l1w, 30) && readFloats(f, l1b, 1);
  fclose(f);
  return ok;
}

struct Graph {  // node 0,1 terminals; cell k at node k+2
  std::vector<int> cells;       // board cell per node (index = node-2)
  std::vector<int> start, nbr;  // CSR adjacency
  int n() const { return (int)cells.size() + 2; }
};

static void snapshot(const State &s, Graph &g) {
  g.cells.clear();
  int idx[NV];
  std::fill(idx, idx + NV, -1);
  idx[0] = 0; idx[1] = 1;
  int next = 2;
  for (int v = 2; v < NV; v++)
    if (!s.removed[v]) { idx[v] = next++; g.cells.push_back(v - 2); }
  const B128 *a = s.adj[s.onturn];
  g.start.assign(next + 1, 0);
  g.nbr.clear();
  int order[NV], k = 0;
  order[k++] = 0; order[k++] = 1;
  for (int v = 2; v < NV; v++) if (!s.removed[v]) order[k++] = v;
  for (int i = 0; i < k; i++) {
    int nb[NV];
    int m = a[order[i]].bits(nb);
    g.start[i] = (int)g.nbr.size();
    for (int j = 0; j < m; j++) g.nbr.push_back(idx[nb[j]]);
  }
  g.start[k] = (int)g.nbr.size();
}

struct Scratch {
  std::vector<float> h, mean, a, b, body, p1, p2, v1, v2;
};

template <int OUT>
static void sageLayerT(const Sage &L, const Graph &g, const float *h, float *out, float *mean, int n) {
  const int in = L.in;
  for (int i = 0; i < n; i++) {
    float *m = mean + (size_t)i * in;
    for (int k = 0; k < in; k++) m[k] = 0.f;
    int d = g.start[i + 1] - g.start[i];
    for (int e = g.start[i]; e < g.start[i + 1]; e++) {
      const float *src = h + (size_t)g.nbr[e] * in;
      for (int k = 0; k < in; k++) m[k] += src[k];
    }
    float inv = 1.f / (float)std::max(d, 1);
    for (int k = 0; k < in; k++) m[k] *= inv;
  }
  for (int i = 0; i < n; i++) {
    alignas(32) float acc[OUT];
    const float *m = mean + (size_t)i * in, *x = h + (size_t)i * in;
    for (int c = 0; c < OUT; c++) acc[c] = L.b[c];
    for (int k = 0; k < in; k++) {
      const float mk = m[k], xk = x[k];
      const float *wl = &L.wl[(size_t)k * OUT], *wr = &L.wr[(size_t)k * OUT];
      for (int c = 0; c < OUT; c++) acc[c] += mk * wl[c] + xk * wr[c];
    }
    float *y = out + (size_t)i * OUT;
    for (int c = 0; c < OUT; c++) y[c] = acc[c];
  }
}

static void sageLayer(const Sage &L, const Graph &g, const float *h, float *out, float *mean, int n) {
  if (L.out == 60) sageLayerT<60>(L, g, h, out, mean, n);
  else sageLayerT<1>(L, g, h, out, mean, n);
}

struct Eval {
  std::vector<float> prior;  // over cells (node-2), softmax over playable
  float value = 0.f;         // for the side to move
};

static void relu(float *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = x[i] > 0.f ? x[i] : 0.f; }

static void forward(const Net &net, const Graph &g, Scratch &sc, Eval &ev) {
  const int n = g.n();
  const size_t need = (size_t)n * 60;
  for (auto *v : {&sc.mean, &sc.a, &sc.b, &sc.body, &sc.p1, &sc.v1, &sc.v2})
    if (v->size() < need) v->resize(need);
  if (sc.h.size() < (size_t)n * 3) sc.h.resize((size_t)n * 3);
  if (sc.p2.size() < (size_t)n) sc.p2.resize(n);
  float *m = sc.mean.data();
  float *h = sc.h.data();
  std::fill(h, h + (size_t)n * 3, 0.f);
  h[0] = 1.f; h[3] = 1.f;  // terminals carry feature 0
  const float *x = h;
  float *y = sc.a.data();
  for (int i = 0; i < 15; i++) {
    sageLayer(net.body[i], g, x, y, m, n);
    if (i + 1 < 15) relu(y, need);
    x = y;
    y = (y == sc.a.data()) ? sc.b.data() : sc.a.data();
  }
  float *body = const_cast<float *>(x);
  sageLayer(net.policy[0], g, body, sc.p1.data(), m, n);
  relu(sc.p1.data(), need);
  sageLayer(net.policy[1], g, sc.p1.data(), sc.p2.data(), m, n);
  sageLayer(net.value[0], g, body, sc.v1.data(), m, n);
  relu(sc.v1.data(), need);
  sageLayer(net.value[1], g, sc.v1.data(), sc.v2.data(), m, n);
  const float *v2 = sc.v2.data();
  const float *p2 = sc.p2.data();
  float pooled[240];
  for (int c = 0; c < 60; c++) { pooled[c] = 0; pooled[60 + c] = -INFINITY; pooled[120 + c] = INFINITY; }
  for (int i = 0; i < n; i++) {
    const float *row = v2 + (size_t)i * 60;
    for (int c = 0; c < 60; c++) {
      pooled[c] += row[c];
      pooled[60 + c] = std::max(pooled[60 + c], row[c]);
      pooled[120 + c] = std::min(pooled[120 + c], row[c]);
    }
  }
  for (int c = 0; c < 60; c++) pooled[180 + c] = pooled[c] / (float)n;
  float hid[30];
  for (int c = 0; c < 30; c++) hid[c] = net.l0b[c];
  for (int k = 0; k < 240; k++) {
    float pk = pooled[k];
    const float *w = &net.l0w[(size_t)k * 30];
    for (int c = 0; c < 30; c++) hid[c] += pk * w[c];
  }
  float out = net.l1b[0];
  for (int c = 0; c < 30; c++) out += (hid[c] > 0.f ? hid[c] : 0.f) * net.l1w[c];
  ev.value = std::tanh(out);
  const int cnt = n - 2;
  ev.prior.assign(cnt, 0.f);
  float mx = -INFINITY;
  for (int i = 0; i < cnt; i++) mx = std::max(mx, p2[i + 2]);
  float tot = 0;
  for (int i = 0; i < cnt; i++) { ev.prior[i] = std::exp(p2[i + 2] - mx); tot += ev.prior[i]; }
  for (int i = 0; i < cnt; i++) ev.prior[i] /= tot;
}

// --------------------------------------------------------------------- MCTS
struct Node {
  State st;
  std::vector<int> cells;
  std::vector<float> P, W;
  std::vector<int> N, kid;
  bool expanded = false, terminal = false;
  float termValue = 0.f;
};

static bool sameState(const State &a, const State &b) {
  if (a.onturn != b.onturn) return false;
  for (int v = 0; v < NV; v++) {
    if (a.removed[v] != b.removed[v]) return false;
    for (int g = 0; g < 2; g++)
      if (a.adj[g][v].w[0] != b.adj[g][v].w[0] || a.adj[g][v].w[1] != b.adj[g][v].w[1]) return false;
  }
  return true;
}

struct Searcher {
  const Net &net;
  int threads;
  double cpuct = 2.2, fpu = 0.0;  // tuned by engine-vs-engine matches (rl/tune_time.py)
  int batchOverride = 0;           // leaves per batch; 0 = max(8, 2*threads)
  double virtualRate = 0;  // >0: budgets are simulation counts (seconds * rate), not wall time
  std::vector<std::unique_ptr<Node>> nodes;
  std::vector<Scratch> scratch;
  Searcher(const Net &n, int t) : net(n), threads(t), scratch(t) {}

  // Keep only the subtree under ``newRoot`` (which becomes node 0); frees everything else.
  void compact(int newRoot) {
    std::vector<int> order{newRoot}, remap(nodes.size(), -1);
    remap[newRoot] = 0;
    for (size_t i = 0; i < order.size(); i++)
      for (int k : nodes[order[i]]->kid)
        if (k >= 0 && remap[k] < 0) { remap[k] = (int)order.size(); order.push_back(k); }
    std::vector<std::unique_ptr<Node>> fresh;
    fresh.reserve(order.size());
    for (int o : order) fresh.push_back(std::move(nodes[o]));
    for (auto &p : fresh) for (int &k : p->kid) if (k >= 0) k = remap[k];
    nodes.swap(fresh);
  }

  int newNode(const State &s) {
    auto nd = std::make_unique<Node>();
    nd->st = s;
    int w = nd->st.winner();
    if (w >= 0) { nd->terminal = true; nd->termValue = (w == nd->st.onturn) ? 1.f : -1.f; }
    nodes.push_back(std::move(nd));
    return (int)nodes.size() - 1;
  }

  void evaluateBatch(const std::vector<int> &ids, std::vector<float> &values) {
    values.assign(ids.size(), 0.f);
    std::vector<Graph> graphs(ids.size());
    std::vector<Eval> evs(ids.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int i = 0; i < (int)ids.size(); i++) {
#ifdef _OPENMP
      int tid = omp_get_thread_num();
#else
      int tid = 0;
#endif
      snapshot(nodes[ids[i]]->st, graphs[i]);
      forward(net, graphs[i], scratch[tid], evs[i]);
    }
    for (size_t i = 0; i < ids.size(); i++) {
      Node &nd = *nodes[ids[i]];
      nd.cells = graphs[i].cells;
      nd.P = evs[i].prior;
      nd.N.assign(nd.cells.size(), 0);
      nd.W.assign(nd.cells.size(), 0.f);
      nd.kid.assign(nd.cells.size(), -1);
      nd.expanded = true;
      values[i] = evs[i].value;
    }
  }

  int select(const Node &nd) const {
    int tot = 0;
    float sw = 0;
    bool any = false;
    for (size_t i = 0; i < nd.N.size(); i++) { tot += nd.N[i]; sw += nd.W[i]; if (nd.N[i] > 0) any = true; }
    float parentQ = any ? sw / (float)std::max(tot, 1) : 0.f;
    double sq = std::sqrt((double)tot + 1.0);
    int best = 0;
    double bs = -1e30;
    for (size_t i = 0; i < nd.N.size(); i++) {
      double q = nd.N[i] > 0 ? nd.W[i] / (double)nd.N[i] : parentQ - fpu;
      double u = cpuct * nd.P[i] * sq / (1.0 + nd.N[i]);
      if (q + u > bs) { bs = q + u; best = (int)i; }
    }
    return best;
  }

  // Runs until the deadline or maxSims; returns root node index.
  // ``softFrac`` in (0,1]: after that fraction of the time, stop early once the leading move
  // cannot be overtaken (its lead exceeds the visits the remaining time could add).
  int search(const State &root_state, Clock::time_point deadline, long maxSims, long &simsDone,
             double softFrac = 1.0, std::mt19937 *noiseRng = nullptr, bool reuse = false) {
    int root;
    if (reuse) {
      root = 0;  // the reused subtree was compacted so that its root is node 0, already expanded
    } else {
      nodes.clear();
      root = newNode(root_state);
      std::vector<float> vals;
      evaluateBatch({root}, vals);
    }
    (void)noiseRng;
    simsDone = 0;
    const auto tStart = Clock::now();
    const int batch = batchOverride > 0 ? batchOverride : std::max(8, threads * 2);
    struct Path { std::vector<std::pair<int, int>> edges; int leaf; int kind; };  // kind 0 new,1 terminal,2 collision
    const size_t kMaxNodes = 500000;  // ~3 GB; marking allows 8 GB per bot
    while (simsDone < maxSims && nodes.size() < kMaxNodes && (virtualRate > 0 || Clock::now() < deadline)) {
      std::vector<Path> paths;
      std::vector<int> fresh;
      for (int b = 0; b < batch && simsDone + (long)paths.size() < maxSims; b++) {
        int cur = root;
        Path p;
        while (true) {
          Node &nd = *nodes[cur];
          int k = select(nd);
          p.edges.push_back({cur, k});
          nd.N[k] += 1;
          nd.W[k] -= 1.f;  // virtual loss
          if (nd.kid[k] < 0) {
            State child = nd.st;
            child.play(nd.cells[k]);
            int id = newNode(child);
            nodes[cur]->kid[k] = id;
            p.leaf = id;
            if (nodes[id]->terminal) p.kind = 1; else { p.kind = 0; fresh.push_back(id); }
            break;
          }
          int kid = nd.kid[k];
          if (nodes[kid]->terminal) { p.leaf = kid; p.kind = 1; break; }
          if (!nodes[kid]->expanded) { p.leaf = kid; p.kind = 2; break; }
          cur = kid;
        }
        paths.push_back(std::move(p));
      }
      std::vector<float> values;
      if (!fresh.empty()) evaluateBatch(fresh, values);
      for (auto &p : paths) {
        if (p.kind == 2) {
          for (auto &e : p.edges) { nodes[e.first]->N[e.second] -= 1; nodes[e.first]->W[e.second] += 1.f; }
          continue;
        }
        float v;
        if (p.kind == 1) v = nodes[p.leaf]->termValue;
        else {
          size_t pos = std::find(fresh.begin(), fresh.end(), p.leaf) - fresh.begin();
          v = values[pos];
        }
        float val = -v;
        for (int i = (int)p.edges.size() - 1; i >= 0; i--) {
          nodes[p.edges[i].first]->W[p.edges[i].second] += 1.f + val;
          val = -val;
        }
        simsDone++;
      }
      if (softFrac < 1.0) {
        double total = virtualRate > 0 ? (double)maxSims : std::chrono::duration<double>(deadline - tStart).count();
        double el = virtualRate > 0 ? (double)simsDone : std::chrono::duration<double>(Clock::now() - tStart).count();
        if (el >= softFrac * total) {
          const Node &r = *nodes[root];
          long best = 0, second = 0;
          for (int n : r.N) { if (n > best) { second = best; best = n; } else if (n > second) second = n; }
          double rate = simsDone / std::max(el, 1e-6);
          double couldAdd = virtualRate > 0 ? total - el : rate * std::max(total - el, 0.0);
          if (best - second > couldAdd) break;
        }
      }
    }
    return root;
  }
};

// ------------------------------------------------------------- opening book
// Position key = XOR of Zobrist values of the stones (same generator as rl/opening_book.py).
static uint64_t splitmixNext(uint64_t &st) {
  st += 0x9E3779B97F4A7C15ULL;
  uint64_t z = st;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
static const std::unordered_map<uint64_t, int> &bookTable() {
  static const std::unordered_map<uint64_t, int> t = [] {
    std::unordered_map<uint64_t, int> m;
    for (int i = 0; i < BOOK_SIZE; i++) m[BOOK_KEYS[i]] = BOOK_MOVES[i];
    return m;
  }();
  return t;
}
static int bookLookup(const std::vector<std::string> &rows) {
  static std::vector<uint64_t> Z = [] {
    std::vector<uint64_t> z(CELLS * 2);
    uint64_t st = 0x123456789ABCDEFULL;
    for (auto &v : z) v = splitmixNext(st);
    return z;
  }();
  uint64_t key = 0;
  for (int r = 0; r < SIZE; r++)
    for (int c = 0; c < SIZE; c++) {
      if (rows[r][c] == 'R') key ^= Z[(r * SIZE + c) * 2];
      else if (rows[r][c] == 'B') key ^= Z[(r * SIZE + c) * 2 + 1];
    }
  auto it = bookTable().find(key);
  if (it == bookTable().end()) return -1;
  int cell = it->second;
  return rows[cell / SIZE][cell % SIZE] == '0' ? cell : -1;
}

// ------------------------------------------------------------------ agent
struct Agent {
  Net net;
  int threads = 8;
  bool iAmRed = true;
  std::vector<int> history;  // cells in play order
  double usedSec = 0;
  int myMoves = 0;
  std::mt19937 rng{12345};
  bool verbose = false;
  double virtualRate = 0;   // see Searcher::virtualRate
  double cpuct = 2.2, fpu = 0.0;  // search constants (tunable via HEX_CPUCT / HEX_FPU)
  int batch = 0;                   // HEX_BATCH: leaves per batch (0 = auto)
  double virtualSpent = 0;  // virtual seconds spent in the current request
  int explore = 0;          // sample the first N own moves from the visit distribution
  bool noReuse = true;      // tree reuse is off unless HEX_REUSE is set (measured no strength gain)
  std::unique_ptr<Searcher> tree;   // search tree kept between our moves
  std::vector<int> treeHist;        // move history at the tree's root
  bool treeValid = false;
  long reusedNodes = 0;

  State stateFromHistory() const {
    State s = State::initial();
    for (int c : history) s.play(c);
    return s;
  }

  // history sanity: rebuild from the board when messages and board disagree
  void syncHistory(const std::vector<std::string> &rows) {
    std::vector<int> red, blue;
    for (int r = 0; r < SIZE; r++)
      for (int c = 0; c < SIZE; c++) {
        if (rows[r][c] == 'R') red.push_back(r * SIZE + c);
        else if (rows[r][c] == 'B') blue.push_back(r * SIZE + c);
      }
    std::vector<char> inHist(CELLS, 0);
    bool ok = history.size() == red.size() + blue.size();
    for (int c : history) inHist[c] = 1;
    for (int c : red) ok = ok && inHist[c];
    for (int c : blue) ok = ok && inHist[c];
    if (ok) return;
    history.clear();
    size_t i = 0, j = 0;
    while (i < red.size() || j < blue.size()) {
      if (i < red.size()) history.push_back(red[i++]);
      if (j < blue.size()) history.push_back(blue[j++]);
    }
  }

  // If the opponent's last move intruded into a virtual connection of ours, return the partner cell.
  int intrusionReply(const std::vector<std::string> &rows) const {
    if (history.empty()) return -1;
    State s = State::initial();
    for (size_t i = 0; i + 1 < history.size(); i++) s.play(history[i]);
    int opp = s.onturn, me = 1 - opp, v = history.back() + 2;
    if (!s.removed[v]) return -1;  // an ordinary move: the search handles it
    int pv = s.partner[me][v];
    if (pv < 0) return -1;
    int cell = pv - 2;
    return rows[cell / SIZE][cell % SIZE] == '0' ? cell : -1;
  }

  // shortest path completion for positions the graph has already resolved
  int finishMove(const std::vector<std::string> &rows, int colour, int last) {
    const int dr[6] = {0, 0, -1, -1, 1, 1}, dc[6] = {-1, 1, 0, 1, 0, -1};
    auto cell = [&](int r, int c) { return rows[r][c]; };
    char mine = colour == RED ? 'R' : 'B', opp = colour == RED ? 'B' : 'R';
    std::vector<int> dist(CELLS, 1 << 29), par(CELLS, -1);
    std::vector<std::pair<int, int>> dq;
    std::vector<std::vector<int>> buckets(CELLS + 2);
    auto cost = [&](int r, int c) { return cell(r, c) == mine ? 0 : 1; };
    std::vector<int> order;
    // Dijkstra with a simple priority queue
    using PQ = std::pair<int, int>;
    std::priority_queue<PQ, std::vector<PQ>, std::greater<PQ>> pq;
    for (int k = 0; k < SIZE; k++) {
      int r = colour == RED ? 0 : k, c = colour == RED ? k : 0;
      if (cell(r, c) == opp) continue;
      int id = r * SIZE + c;
      dist[id] = cost(r, c);
      pq.push({dist[id], id});
    }
    int goal = -1;
    while (!pq.empty()) {
      auto [d, id] = pq.top(); pq.pop();
      if (d > dist[id]) continue;
      int r = id / SIZE, c = id % SIZE;
      if ((colour == RED ? r : c) == SIZE - 1) { goal = id; break; }
      for (int k = 0; k < 6; k++) {
        int rr = r + dr[k], cc = c + dc[k];
        if (rr < 0 || rr >= SIZE || cc < 0 || cc >= SIZE || cell(rr, cc) == opp) continue;
        int q = rr * SIZE + cc, nd = d + cost(rr, cc);
        if (nd < dist[q]) { dist[q] = nd; par[q] = id; pq.push({nd, q}); }
      }
    }
    std::vector<int> path;
    for (int id = goal; id >= 0; id = par[id]) if (cell(id / SIZE, id % SIZE) == '0') path.push_back(id);
    if (path.empty())
      for (int i = 0; i < CELLS; i++) if (cell(i / SIZE, i % SIZE) == '0') path.push_back(i);
    if (last >= 0) {
      int lr = last / SIZE, lc = last % SIZE;
      std::sort(path.begin(), path.end(), [&](int a, int b) {
        return std::abs(a / SIZE - lr) + std::abs(a % SIZE - lc) < std::abs(b / SIZE - lr) + std::abs(b % SIZE - lc);
      });
    }
    return path[0];
  }

  // Time allocation. ``tMean`` is the target mean seconds per own move (the speed/strength knob);
  // the budget follows a bell curve over our move number (mid-game decides games, the opening
  // is cheap and the endgame has few options), with a safety cap from the time left.
  double tMean = 1.0;
  double budgetSeconds() const {
    const int N = 22;           // expected number of our moves
    const double mu = 9.0, sigma = 4.5, floorFrac = 0.15;
    auto w = [&](double x) { return std::exp(-(x - mu) * (x - mu) / (2 * sigma * sigma)); };
    double sum = 0;
    for (int j = 0; j < N; j++) sum += w(j);
    double b = tMean * N * w(myMoves) / sum;
    b = std::max(b, floorFrac * tMean);
    const double total = 300.0, margin = 25.0;
    double remaining = std::max(total - margin - usedSec, 0.0);
    b = std::min(b, remaining * 0.25);
    return std::max(b, 0.05);
  }

  // Finds the node for the current position inside the stored tree (following the moves played since the
  // tree's root), verifies it matches exactly, and makes it the new root. Returns false if it cannot be reused.
  bool prepareReuse(const State &st, const std::vector<int> &hist) {
    reusedNodes = 0;
    if (noReuse || !tree || !treeValid || treeHist.size() > hist.size() || hist.size() - treeHist.size() > 4) return false;
    if (!std::equal(treeHist.begin(), treeHist.end(), hist.begin())) return false;
    int cur = 0;
    for (size_t i = treeHist.size(); i < hist.size(); i++) {
      Node &nd = *tree->nodes[cur];
      if (!nd.expanded) return false;
      int k = -1;
      for (size_t j = 0; j < nd.cells.size(); j++) if (nd.cells[j] == hist[i]) { k = (int)j; break; }
      if (k < 0 || nd.kid[k] < 0) return false;
      cur = nd.kid[k];
    }
    Node &target = *tree->nodes[cur];
    if (!target.expanded || target.terminal || !sameState(target.st, st)) return false;
    tree->compact(cur);
    reusedNodes = (long)tree->nodes.size();
    return true;
  }

  int bestMove(const State &st, double seconds, double *rootValue = nullptr, long *sims = nullptr, double softFrac = 1.0,
               const std::vector<int> *hist = nullptr) {
    bool reuse = hist && prepareReuse(st, *hist);
    if (!reuse) reusedNodes = 0;
    if (!tree || !reuse) tree.reset(new Searcher(net, threads));
    Searcher &s = *tree;
    s.virtualRate = virtualRate;
    s.cpuct = cpuct;
    s.fpu = fpu;
    s.batchOverride = batch;
    long done = 0;
    long maxSims = virtualRate > 0 ? (long)(seconds * virtualRate) : (1L << 40);
    int root = s.search(st, Clock::now() + std::chrono::microseconds((long)(seconds * 1e6)), maxSims, done, softFrac, nullptr, reuse);
    treeValid = hist != nullptr && !noReuse;
    if (treeValid) treeHist = *hist;
    if (virtualRate > 0) virtualSpent += done / virtualRate;
    Node &nd = *s.nodes[root];
    int bi = 0;
    for (size_t i = 1; i < nd.N.size(); i++) if (nd.N[i] > nd.N[bi]) bi = (int)i;
    if (myMoves < explore && nd.N.size() > 1) {  // diversify openings in self-play tests
      long tot = 0; for (int n : nd.N) tot += n;
      long r = (long)(rng() % std::max(tot, 1L));
      for (size_t i = 0; i < nd.N.size(); i++) { r -= nd.N[i]; if (r < 0) { bi = (int)i; break; } }
    }
    if (rootValue) {
      float sw = 0; int tot = 0;
      for (size_t i = 0; i < nd.N.size(); i++) { sw += nd.W[i]; tot += nd.N[i]; }
      *rootValue = tot ? sw / tot : 0.0;
    }
    if (sims) *sims = done;
    return nd.cells[bi];
  }

  // pie-rule opening: a first move the net rates as roughly balanced
  int firstMove() {
    if (const char *f = getenv("HEX_FIRST")) return std::atoi(f);
    // KataHex rates (1,2) and its mirror (9,8) as the best first moves: even a perfect opponent
    // can only keep ~80% for the side it picks, and weaker opponents often misjudge them.
    static const int pool[2] = {1 * SIZE + 2, 9 * SIZE + 8};
    return pool[rng() % 2];
  }

  // Pie rule as second player: swap when KataHex (offline table) rates the opening above 50% for Red.
  bool wantsSwap() {
    if (history.size() != 1) return false;
    return OPENING_RED_WINRATE[history[0]] > 0.5f;
  }

  std::string respond(const std::string &line) {
    std::vector<std::string> f;
    {
      std::string cur;
      for (char ch : line) { if (ch == ';') { f.push_back(cur); cur.clear(); } else cur += ch; }
      f.push_back(cur);
    }
    if (f.size() < 4) return "";
    auto t0 = Clock::now();
    virtualSpent = 0;
    const std::string &type = f[0];
    std::vector<std::string> rows;
    { std::string cur; for (char ch : f[2]) { if (ch == ',') { rows.push_back(cur); cur.clear(); } else cur += ch; } rows.push_back(cur); }
    int turn = std::stoi(f[3]);
    int oppCell = -1;
    if (type == "START") { history.clear(); iAmRed = true; }
    else if (type == "SWAP") { iAmRed = !iAmRed; }
    else if (type == "CHANGE") {
      int x, y;
      if (sscanf(f[1].c_str(), "%d,%d", &x, &y) == 2) { oppCell = x * SIZE + y; history.push_back(oppCell); }
    }
    syncHistory(rows);
    std::string out;
    if (turn == 1) {
      int c = firstMove();
      history.push_back(c);
      out = std::to_string(c / SIZE) + "," + std::to_string(c % SIZE);
    } else if (turn == 2 && type == "CHANGE" && wantsSwap()) {
      iAmRed = !iAmRed;
      out = "-1,-1";
    } else if (int bm = bookLookup(rows); bm >= 0) {
      history.push_back(bm);  // KataHex opening book (exact position match)
      myMoves++;
      if (verbose) fprintf(stderr, "book move %d\n", bm);
      out = std::to_string(bm / SIZE) + "," + std::to_string(bm % SIZE);
    } else if (turn == 2 && type == "CHANGE" && history.size() == 1 && OPENING_REPLY[history[0]] >= 0 &&
               rows[OPENING_REPLY[history[0]] / SIZE][OPENING_REPLY[history[0]] % SIZE] == '0') {
      int c = OPENING_REPLY[history[0]];  // KataHex book reply to an opening we do not swap
      history.push_back(c);
      myMoves++;
      out = std::to_string(c / SIZE) + "," + std::to_string(c % SIZE);
    } else {
      State s = stateFromHistory();
      int c;
      int reply = type == "CHANGE" ? intrusionReply(rows) : -1;
      if (reply >= 0) { c = reply; if (verbose) fprintf(stderr, "intrusion reply %d\n", c); }
      else {
        bool hasCells = false;
        for (int v = 2; v < NV; v++) if (!s.removed[v]) { hasCells = true; break; }
        if (!hasCells) c = finishMove(rows, s.onturn, oppCell);
        else { long sims = 0; double bud = budgetSeconds(); auto tm = Clock::now(); c = bestMove(s, bud, nullptr, &sims, 0.3, &history);
          if (verbose) fprintf(stderr, "move %d budget %.2fs used %.2fs sims=%ld reused_nodes=%ld total=%.1fs\n", myMoves, bud, std::chrono::duration<double>(Clock::now() - tm).count(), sims, reusedNodes, usedSec); }
      }
      history.push_back(c);
      myMoves++;
      out = std::to_string(c / SIZE) + "," + std::to_string(c % SIZE);
    }
    usedSec += virtualRate > 0 ? virtualSpent : std::chrono::duration<double>(Clock::now() - t0).count();
    return out;
  }
};

static std::vector<int> parseList(const std::string &s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::stoi(tok));
  return v;
}

int main(int argc, char **argv) {
  std::string weights = argc > 1 ? argv[1] : "weights.bin";
  Agent agent;
  if (!agent.net.load(weights)) {
    fprintf(stderr, "cannot load weights from %s\n", weights.c_str());
    return 1;
  }
  int hw = (int)std::thread::hardware_concurrency();
  agent.threads = std::max(1, std::min(8, hw ? hw : 4));
  if (const char *t = getenv("HEX_THREADS")) agent.threads = std::max(1, atoi(t));
  agent.verbose = getenv("HEX_VERBOSE") != nullptr;
  if (const char *t = getenv("HEX_VIRTUAL_RATE")) agent.virtualRate = atof(t);
  agent.noReuse = getenv("HEX_REUSE") == nullptr;  // tree reuse is OFF by default: it measured no strength gain (50-51%)
  if (const char *t = getenv("HEX_CPUCT")) agent.cpuct = atof(t);
  if (const char *t = getenv("HEX_FPU")) agent.fpu = atof(t);
  if (const char *t = getenv("HEX_BATCH")) agent.batch = atoi(t);
  if (const char *t = getenv("HEX_EXPLORE")) agent.explore = atoi(t);
  if (const char *t = getenv("HEX_SEED")) agent.rng.seed((unsigned)atoi(t));
  if (const char *t = getenv("HEX_TMEAN")) agent.tMean = std::max(0.05, atof(t));
  std::ios::sync_with_stdio(false);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.rfind("DBG;", 0) == 0) {
      auto h = parseList(line.substr(4, line.find(';', 4) - 4));
      State s = State::initial();
      for (int c : h) s.play(c);
      Graph g; snapshot(s, g);
      Scratch sc; Eval ev; forward(agent.net, g, sc, ev);
      long chk = 0;
      for (int i = 0; i < g.n(); i++)
        for (int e = g.start[i]; e < g.start[i + 1]; e++) chk += (long)(i * 131 + g.nbr[e]) % 1000003;
      printf("n=%d edges=%d chk=%ld winner=%d onturn=%d value=%.6f\n", g.n(), (int)g.nbr.size(), chk, s.winner(), s.onturn, ev.value);
      printf("cells");
      for (int c : g.cells) printf(" %d", c);
      printf("\nprior");
      for (float p : ev.prior) printf(" %.6f", p);
      printf("\n");
      fflush(stdout);
      continue;
    }
    if (line.rfind("SEARCH;", 0) == 0) {
      size_t a = line.find(';', 7);
      auto h = parseList(line.substr(7, a - 7));
      double ms = std::stod(line.substr(a + 1));
      State s = State::initial();
      for (int c : h) s.play(c);
      double v = 0; long sims = 0;
      auto t0 = Clock::now();
      int c = agent.bestMove(s, ms / 1000.0, &v, &sims);
      double el = std::chrono::duration<double>(Clock::now() - t0).count();
      printf("move=%d value=%.4f sims=%ld secs=%.2f sims_per_sec=%.0f\n", c, v, sims, el, sims / el);
      fflush(stdout);
      continue;
    }
    std::string r = agent.respond(line);
    if (r.empty()) break;
    std::cout << r << std::endl;
  }
  return 0;
}
