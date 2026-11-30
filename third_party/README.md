# MoHex 2.0

MoHex is a local benchmarking opponent for COMP34111 Hex. The submodule pins
`9d4784f23e5edb93e516bad7bbb685ec2fe80758`, a commit reconstructed from the exact
source tree used to generate the 10,000-game GraphAra corpus.

The source uses [upstream Benzene commit `9561476`](https://github.com/hexanna1/benzene-vanilla-cmake/tree/95614769bafc9850a3cc54974660bb1795db6086).
It includes the endgame move-selection fix from [`7c5e27b`](https://github.com/cgao3/benzene-vanilla-cmake/commit/7c5e27b)
and the missing return fix in `HexBoard.cpp` from [`c80d3d3`](https://github.com/hexanna1/benzene-vanilla-cmake/commit/c80d3d3be151fb70082c49b5f6ac58c36a809899).
The checked-in Git bundle carries the reconstructed commit and uses `9561476`
as its prerequisite.

With CMake, a C++ compiler, Boost and Berkeley DB development packages
installed, run this from the team repository root to fetch the pinned commit
and build it.

```sh
bash third_party/build_mohex.sh
```

Run `build/mohex/src/mohex/mohex` as a separate executable. Keep the engine
outside the coursework submission archive.

## Licence and attribution

Benzene's upstream README identifies its licence as the GNU Lesser General
Public License, version 3. See the [upstream licence and copyright notices](mohex/COPYING.LESSER)
and the [GNU GPL v3 text](https://www.gnu.org/licenses/gpl-3.0.html) incorporated
by the LGPL. Preserve the upstream notices if redistributing the engine or its
source. Any separate distribution
of a compiled MoHex binary needs its own corresponding-source and licence
review.
