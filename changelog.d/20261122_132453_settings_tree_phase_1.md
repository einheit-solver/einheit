### Added

- A settings file can state the settings schema it was written for with a top-level `config_version` key. A file without it is read as the current version, 0, and a file that states a newer version than the binary reads is refused.
