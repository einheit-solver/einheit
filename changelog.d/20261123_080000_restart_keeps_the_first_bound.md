### Fixed

- A MILP solve whose restarted search stopped at a limit before its root finished reported an infinite gap. It now reports the bound the search before the restart proved, and the gap to it.
