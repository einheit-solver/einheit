\ A symmetric TSP over six cities as a 2-matching: one binary per edge,
\ and each city's degree row says two of its edges are chosen.
Minimize
 cost: 4 x0_1 + 4 x0_2 + 20 x0_3 + 24 x0_4 + 22 x0_5 + 4 x1_2 + 16 x1_3 + 20 x1_4 + 18 x1_5 + 18 x2_3 + 22 x2_4 + 20 x2_5 + 4 x3_4 + 4 x3_5 + 4 x4_5
Subject To
 deg0: x0_1 + x0_2 + x0_3 + x0_4 + x0_5 = 2
 deg1: x0_1 + x1_2 + x1_3 + x1_4 + x1_5 = 2
 deg2: x0_2 + x1_2 + x2_3 + x2_4 + x2_5 = 2
 deg3: x0_3 + x1_3 + x2_3 + x3_4 + x3_5 = 2
 deg4: x0_4 + x1_4 + x2_4 + x3_4 + x4_5 = 2
 deg5: x0_5 + x1_5 + x2_5 + x3_5 + x4_5 = 2
Binary
 x0_1 x0_2 x0_3 x0_4 x0_5 x1_2 x1_3 x1_4 x1_5 x2_3 x2_4 x2_5 x3_4 x3_5 x4_5
End
