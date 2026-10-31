NAME          SECTIONS
* Hand-authored fixture for the einheit-lp MPS parser tests.
* Exercises every row sense (N/L/G/E), a RANGES entry, and every BOUNDS
* type (UP/LO/FX/FR/MI/PL/BV) exactly once. Authored for this repository
* and placed in the public domain; not derived from any third-party file.
*
* Variables: x1 x2 x3 x4 x5 x6 x7
* Rows:  cost (N), cle (L), cge (G), ceq (E), crng (L, ranged)
ROWS
 N  cost
 L  cle
 G  cge
 E  ceq
 L  crng
COLUMNS
    x1        cost          1.0   cle           2.0
    x1        cge           1.0
    x2        cost          3.0   ceq           1.0
    x2        crng          4.0
    x3        cle           1.0   cge           2.0
    x4        ceq           5.0
    x5        cost          2.0   cle           1.0
    x6        crng          1.0
    x7        cost         -1.0   cge           3.0
RHS
    rhs       cle          10.0   cge           4.0
    rhs       ceq           7.0   crng          8.0
RANGES
    rng       crng          6.0
BOUNDS
 UP BND       x1            5.0
 LO BND       x2            1.0
 FX BND       x3            2.0
 FR BND       x4
 MI BND       x5
 PL BND       x6
 BV BND       x7
ENDATA
