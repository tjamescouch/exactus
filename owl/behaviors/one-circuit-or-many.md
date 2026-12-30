# one-circuit-or-many

says when a partial truth table fixes one circuit, when several fit it equally well, and how the workbench shows the difference.

here a circuit is the Boolean function of one output, however its gates are drawn. its degree is that of the Walsh polynomial equal to it on every row: `2` for `mux3`, `3` for `maj3`.

## flow

1. the table alone fixes a circuit only when no cell is open: an output with `k` `'?'` cells is matched by exactly `2^k` circuits.
2. a degree cap `K` adds an assumption, that the circuit has degree `K` or less. a table with open cells can then fix it: `mux3` capped at degree `2` is fixed by any `7` of its `8` rows.
3. `sigma_min` measures this. above `0`, at most one polynomial passes through the specified cells, so at most one circuit of degree `<= K` matches them, and possibly none. at `0`, if one polynomial does, infinitely many do.
4. when `sigma_min > 0` and a circuit of degree `<= K` matches, the recovered gates are that circuit, open cells included, unless the user freed the `'?'` cells to make the gates smaller.
5. otherwise the value of an open cell is a guess. at full degree, `mux3` with one row open comes back as `mux3` for `4` of the `8` rows.
6. the page shows the value the gates give inside each `'?'` cell and marks a row with nothing specified `open`. it shows `sigma_min` and the rank, as `7 of 8` monomials, for the selected output, and says that other circuits fit as well when `sigma_min` is `0` for any output. if the gates are the only circuit of degree `<= K` for each such output, it says that those others are all of higher degree.
7. the verdict itself says whether the gates are the only circuit, the only one of degree `<= K`, or one of several, and the text under it explains, with the number of circuits that match each output. for a table with several outputs, the verdict is that of the least certain one, and the text names each. the search for circuits of degree `<= K` is exact; if it passes `20000` steps it stops, the verdict is one of several, and the text says it was cut short.

three examples. each table has one open cell, so two circuits match it. row `0` is first.

| table | cap | `sigma_min` | of degree `<= K` | what the gates are |
|-------|-----|-------------|------------------|--------------------|
| `0011?101` | `2` | `1.00` | one | `mux3`, the only circuit the assumption allows |
| `0011?101` | none | `0.00` | both | `mux3`, but only by luck; the page says other circuits fit |
| `000?0111` | `1` | `2.00` | neither | `x2·(x0 ∨ x1)`; `maj3` fits as well; the page says that `2` circuits match and none has degree `1` |

## failure modes

- the assumption is false: a circuit of higher degree can still be `EXACT` under the cap, because only the sign of the polynomial has to match the cells. `sigma_min > 0` then says nothing about the open cells, as in the third example.
- `sigma_min == 0` although only one circuit of degree `<= K` matches: the gates may be a different one. `0?0?1000` at degree `2` allows only `00011000`, and the gates give `00001000`. the page says that just one circuit of that degree matches and that it is not these gates.
