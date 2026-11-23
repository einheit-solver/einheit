### Changed

- einheit-form's lazy cuts (subtour elimination for the `Circuit` structure's DFJ formulation) run inside einheit-mip's search instead of in a loop that solved the model again after each round. The search asks each lazy separator about every point it would accept as its incumbent and adds the inequalities the point violates, so one solve proves the optimum of the completed formulation. The `rounds` setting now bounds the root cut loop and the column loop only.

### Fixed

- A lazy formulation solved with few `rounds` could return a point outside its formulation as optimal: `rounds = 0` on a DFJ tour returned two subtours. The answer no longer depends on `rounds`.
