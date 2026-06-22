NAME          MAXIMIZE
* Hand-authored fixture for the einheit-lp MPS parser/solver OBJSENSE path.
* Exercises an explicit `OBJSENSE MAXIMIZE` section (the silent-correctness
* trap: a maximize file must NOT be solved as a minimize). Authored for this
* repository and placed in the public domain; not derived from any third party.
*
*   max 3 x + 2 y   s.t.   x +   y <= 4   (c1)
*                          x + 3 y <= 6   (c2)
*                          x, y >= 0
* Vertices: (0,0)=0, (4,0)=12, (0,2)=4, (3,1)=11  ->  optimum 12 at (4,0).
* Solved as a MINIMIZE (the bug) the optimum would be 0 at the origin, so the
* expected value 12 distinguishes a correct OBJSENSE read from a silent drop.
OBJSENSE
    MAXIMIZE
ROWS
 N  profit
 L  c1
 L  c2
COLUMNS
    x         profit         3.0   c1             1.0
    x         c2             1.0
    y         profit         2.0   c1             1.0
    y         c2             3.0
RHS
    rhs       c1             4.0   c2             6.0
ENDATA
