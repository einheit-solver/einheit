* A model without rows: minimize x1 - 2 x2 + 0 x3 within the columns' bounds.
* Optimum: x1 = 1 (its lower bound), x2 = 4 (its upper bound), objective 1 - 8 = -7.
NAME          BOX
ROWS
 N  COST
COLUMNS
    X1        COST         1.0
    X2        COST        -2.0
    X3        COST         0.0
RHS
BOUNDS
 LO BND       X1           1.0
 UP BND       X1           3.0
 UP BND       X2           4.0
 LO BND       X3           2.0
 UP BND       X3           5.0
ENDATA
