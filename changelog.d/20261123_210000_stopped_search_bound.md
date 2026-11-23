### Fixed

- A MILP solve stopped by a limit before the search had a bound of its own reported the incumbent's objective as its dual bound. It now reports the root LP's bound, or no bound when the root did not finish.
