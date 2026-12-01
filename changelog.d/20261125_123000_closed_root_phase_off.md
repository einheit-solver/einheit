### Changed

- The closed-root phase is off by default (`mip.closed_root.enabled=false`). On today's defaults it finds no point on the stalled roots it fires on, and costs them time. `mip.closed_root.enabled=true` restores it; the other `mip.closed_root.*` settings in these notes shape the phase once it is on.
