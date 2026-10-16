* A small LP with two rows: maximize 3 x + 2 y subject to x + y <= 4, x + 3 y <= 6, x, y >= 0.
* Optimum: x = 4, y = 0, objective 12 (minimized as -12).
NAME          TWOROWS
ROWS
 N  COST
 L  R1
 L  R2
COLUMNS
    X         COST        -3.0   R1           1.0
    X         R2           1.0
    Y         COST        -2.0   R1           1.0
    Y         R2           3.0
RHS
    RHS       R1           4.0   R2           6.0
ENDATA
