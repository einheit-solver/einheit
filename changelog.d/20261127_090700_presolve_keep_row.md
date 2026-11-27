### Changed

- The MIP presolve substitutes a continuous column out of an equation also where its bounds are not implied by the row, and keeps the row as the bound those bounds put on the rest of it (`mip.presolve.substitution.keep_row`, new, on by default). A column with a cost is substituted this way only when it sits in no other row, and a column with a variable bound only when the substitution adds no nonzero.
