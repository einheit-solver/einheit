//! Where a plugin comes from: a crate on crates.io, a git repository, a local crate, or a library
//! built elsewhere; how a command line or a project's plugin list names one; and how a manifest
//! records it, so `update` can rebuild it.

use std::path::{Path, PathBuf};

/// A git reference to build from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GitRef {
    Tag(String),
    Branch(String),
    Rev(String),
}

impl GitRef {
    fn key(&self) -> (&'static str, &str) {
        match self {
            GitRef::Tag(t) => ("tag", t),
            GitRef::Branch(b) => ("branch", b),
            GitRef::Rev(r) => ("rev", r),
        }
    }
}

/// Where a plugin comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Source {
    /// A crate on crates.io, at a version requirement or the newest.
    Registry {
        krate: String,
        version: Option<String>,
    },
    /// A crate in a git repository.
    Git {
        krate: String,
        url: String,
        reference: Option<GitRef>,
    },
    /// A crate in a local directory.
    Path { dir: PathBuf },
    /// A plugin library built elsewhere.
    File(PathBuf),
}

impl Source {
    /// Parse `install`'s arguments: `[<crate>[@<version>]] [--git <url> [--tag|--branch|--rev
    /// <ref>]] [--path <dir>] [--file <library>]`.
    pub(crate) fn from_args(args: &[String]) -> Result<Self, String> {
        let mut krate: Option<String> = None;
        let mut git: Option<String> = None;
        let mut reference: Option<GitRef> = None;
        let mut path: Option<PathBuf> = None;
        let mut file: Option<PathBuf> = None;
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut value = |flag: &str| {
                it.next()
                    .cloned()
                    .ok_or_else(|| format!("`{flag}` needs a value"))
            };
            match a.as_str() {
                "--git" => git = Some(value("--git")?),
                "--tag" => reference = Some(GitRef::Tag(value("--tag")?)),
                "--branch" => reference = Some(GitRef::Branch(value("--branch")?)),
                "--rev" => reference = Some(GitRef::Rev(value("--rev")?)),
                "--path" => path = Some(PathBuf::from(value("--path")?)),
                "--file" => file = Some(PathBuf::from(value("--file")?)),
                flag if flag.starts_with('-') => return Err(format!("unknown flag `{flag}`")),
                spec => {
                    if krate.replace(spec.to_owned()).is_some() {
                        return Err("name one crate to install".to_owned());
                    }
                }
            }
        }
        let given = [git.is_some(), path.is_some(), file.is_some()]
            .iter()
            .filter(|&&b| b)
            .count();
        if given > 1 {
            return Err("give one of `--git`, `--path` and `--file`".to_owned());
        }
        if reference.is_some() && git.is_none() {
            return Err("`--tag`, `--branch` and `--rev` go with `--git`".to_owned());
        }
        if let Some(dir) = path {
            return Ok(Source::Path {
                dir: absolute(&dir),
            });
        }
        if let Some(file) = file {
            return Ok(Source::File(absolute(&file)));
        }
        let spec = krate.ok_or("name the crate to install, or give `--path` or `--file`")?;
        let (name, version) = match spec.split_once('@') {
            Some((n, v)) => (n.to_owned(), Some(v.to_owned())),
            None => (spec, None),
        };
        match git {
            Some(url) => {
                if version.is_some() {
                    return Err(
                        "a git source takes `--tag`, `--branch` or `--rev`, not a version"
                            .to_owned(),
                    );
                }
                Ok(Source::Git {
                    krate: name,
                    url,
                    reference,
                })
            }
            None => Ok(Source::Registry {
                krate: name,
                version,
            }),
        }
    }

    /// The source a project's plugin list names for the plugin `plugin`: a version string is that
    /// crate on crates.io; a table may name `git` (with `tag`, `branch` or `rev`), `path`, or
    /// `crate` when the crate's name is not the plugin's. A `path` is relative to the project
    /// file's directory.
    pub(crate) fn from_requirement(
        plugin: &str,
        spec: &toml::Value,
        project_dir: &Path,
    ) -> Result<Self, String> {
        let field = |t: &toml::Table, key: &str| -> Result<Option<String>, String> {
            match t.get(key) {
                None => Ok(None),
                Some(toml::Value::String(s)) => Ok(Some(s.clone())),
                Some(_) => Err(format!("`plugins.require.{plugin}.{key}` is a string")),
            }
        };
        match spec {
            toml::Value::String(v) => Ok(Source::Registry {
                krate: plugin.to_owned(),
                version: Some(v.clone()),
            }),
            toml::Value::Table(t) => {
                let krate = field(t, "crate")?.unwrap_or_else(|| plugin.to_owned());
                if let Some(dir) = field(t, "path")? {
                    return Ok(Source::Path {
                        dir: absolute(&project_dir.join(dir)),
                    });
                }
                if let Some(url) = field(t, "git")? {
                    let reference = if let Some(tag) = field(t, "tag")? {
                        Some(GitRef::Tag(tag))
                    } else if let Some(branch) = field(t, "branch")? {
                        Some(GitRef::Branch(branch))
                    } else {
                        field(t, "rev")?.map(GitRef::Rev)
                    };
                    return Ok(Source::Git {
                        krate,
                        url,
                        reference,
                    });
                }
                Ok(Source::Registry {
                    krate,
                    version: field(t, "version")?,
                })
            }
            _ => Err(format!(
                "`plugins.require.{plugin}` is a version or a table"
            )),
        }
    }

    /// The source as a manifest records it, after a build that resolved `version` (a crate's
    /// version, for a registry source).
    pub(crate) fn record(&self, version: &str) -> String {
        match self {
            Source::Registry { krate, .. } => format!("crates.io:{krate}@{version}"),
            Source::Git {
                krate,
                url,
                reference,
            } => match reference {
                Some(r) => {
                    let (k, v) = r.key();
                    format!("git:{url}?{k}={v}#{krate}")
                }
                None => format!("git:{url}#{krate}"),
            },
            Source::Path { dir } => format!("path:{}", dir.display()),
            Source::File(file) => format!("file:{}", file.display()),
        }
    }

    /// The source a manifest's record names, to rebuild it: a registry crate at its newest
    /// version, the same git reference, the same directory, the same file.
    pub(crate) fn from_record(record: &str) -> Option<Self> {
        if let Some(rest) = record.strip_prefix("crates.io:") {
            let krate = rest.split_once('@').map_or(rest, |(k, _)| k);
            return Some(Source::Registry {
                krate: krate.to_owned(),
                version: None,
            });
        }
        if let Some(rest) = record.strip_prefix("git:") {
            let (url_ref, krate) = rest.rsplit_once('#')?;
            let (url, reference) = match url_ref.split_once('?') {
                Some((url, q)) => {
                    let (k, v) = q.split_once('=')?;
                    let r = match k {
                        "tag" => GitRef::Tag(v.to_owned()),
                        "branch" => GitRef::Branch(v.to_owned()),
                        "rev" => GitRef::Rev(v.to_owned()),
                        _ => return None,
                    };
                    (url, Some(r))
                }
                None => (url_ref, None),
            };
            return Some(Source::Git {
                krate: krate.to_owned(),
                url: url.to_owned(),
                reference,
            });
        }
        if let Some(dir) = record.strip_prefix("path:") {
            return Some(Source::Path {
                dir: PathBuf::from(dir),
            });
        }
        record
            .strip_prefix("file:")
            .map(|f| Source::File(PathBuf::from(f)))
    }

    /// The dependency line that makes cargo fetch this crate: `<crate> = { … }`. `None` for a
    /// local directory or a built library, which need no fetch.
    pub(crate) fn dependency(&self) -> Option<String> {
        let quoted = |s: &str| toml::Value::String(s.to_owned()).to_string();
        match self {
            Source::Registry { krate, version } => Some(format!(
                "{} = {{ version = {} }}",
                quoted(krate),
                quoted(version.as_deref().unwrap_or("*"))
            )),
            Source::Git {
                krate,
                url,
                reference,
            } => {
                let mut fields = vec![format!("git = {}", quoted(url))];
                if let Some(r) = reference {
                    let (k, v) = r.key();
                    fields.push(format!("{k} = {}", quoted(v)));
                }
                Some(format!("{} = {{ {} }}", quoted(krate), fields.join(", ")))
            }
            Source::Path { .. } | Source::File(_) => None,
        }
    }

    /// The crate's name, when the source names one.
    pub(crate) fn krate(&self) -> Option<&str> {
        match self {
            Source::Registry { krate, .. } | Source::Git { krate, .. } => Some(krate),
            Source::Path { .. } | Source::File(_) => None,
        }
    }
}

/// `path` made absolute against the current directory.
fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn install_arguments_name_one_source() {
        assert_eq!(
            Source::from_args(&args(&["acme@1.2"])).unwrap(),
            Source::Registry {
                krate: "acme".into(),
                version: Some("1.2".into())
            }
        );
        assert_eq!(
            Source::from_args(&args(&["acme", "--git", "https://x/y", "--tag", "v1"])).unwrap(),
            Source::Git {
                krate: "acme".into(),
                url: "https://x/y".into(),
                reference: Some(GitRef::Tag("v1".into()))
            }
        );
        assert!(matches!(
            Source::from_args(&args(&["--path", "/opt/acme"])).unwrap(),
            Source::Path { .. }
        ));
        assert!(matches!(
            Source::from_args(&args(&["--file", "/opt/libacme.so"])).unwrap(),
            Source::File(_)
        ));
        for (bad, why) in [
            (&["a", "b"][..], "one crate"),
            (&[][..], "name the crate"),
            (&["--path", "a", "--file", "b"][..], "one of"),
            (&["a", "--tag", "v1"][..], "go with `--git`"),
            (&["a@1", "--git", "u"][..], "not a version"),
            (&["a", "--git"][..], "needs a value"),
            (&["a", "--fast"][..], "unknown flag"),
        ] {
            let err = Source::from_args(&args(bad)).unwrap_err();
            assert!(err.contains(why), "{bad:?}: {err}");
        }
    }

    #[test]
    fn a_record_rebuilds_the_same_source() {
        for source in [
            Source::Git {
                krate: "acme".into(),
                url: "https://x/y.git".into(),
                reference: Some(GitRef::Rev("abc".into())),
            },
            Source::Git {
                krate: "acme".into(),
                url: "https://x/y.git".into(),
                reference: None,
            },
            Source::Path {
                dir: "/opt/acme".into(),
            },
            Source::File("/opt/libacme.so".into()),
        ] {
            assert_eq!(Source::from_record(&source.record("1.0.0")), Some(source));
        }
        // A registry crate is rebuilt at its newest version.
        let reg = Source::Registry {
            krate: "acme".into(),
            version: Some("1".into()),
        };
        assert_eq!(reg.record("1.4.2"), "crates.io:acme@1.4.2");
        assert_eq!(
            Source::from_record("crates.io:acme@1.4.2"),
            Some(Source::Registry {
                krate: "acme".into(),
                version: None
            })
        );
        assert_eq!(Source::from_record("ftp:x"), None);
    }

    #[test]
    fn a_project_entry_names_its_source() {
        let dir = Path::new("/work/project");
        let value = |text: &str| format!("v = {text}").parse::<toml::Table>().unwrap()["v"].clone();
        assert_eq!(
            Source::from_requirement("acme", &value("\"1.2\""), dir).unwrap(),
            Source::Registry {
                krate: "acme".into(),
                version: Some("1.2".into())
            }
        );
        assert_eq!(
            Source::from_requirement("acme", &value("{ crate = \"acme-plugin\" }"), dir).unwrap(),
            Source::Registry {
                krate: "acme-plugin".into(),
                version: None
            }
        );
        assert_eq!(
            Source::from_requirement("acme", &value("{ path = \"plugins/acme\" }"), dir).unwrap(),
            Source::Path {
                dir: "/work/project/plugins/acme".into()
            }
        );
        assert_eq!(
            Source::from_requirement(
                "acme",
                &value("{ git = \"https://x/y\", branch = \"main\" }"),
                dir
            )
            .unwrap(),
            Source::Git {
                krate: "acme".into(),
                url: "https://x/y".into(),
                reference: Some(GitRef::Branch("main".into()))
            }
        );
        assert!(Source::from_requirement("acme", &value("3"), dir).is_err());
        assert!(Source::from_requirement("acme", &value("{ git = 3 }"), dir).is_err());
    }

    #[test]
    fn a_dependency_line_fetches_the_crate() {
        let reg = Source::Registry {
            krate: "acme".into(),
            version: None,
        };
        assert_eq!(reg.dependency().unwrap(), "\"acme\" = { version = \"*\" }");
        let git = Source::Git {
            krate: "acme".into(),
            url: "https://x/y".into(),
            reference: Some(GitRef::Tag("v1".into())),
        };
        assert_eq!(
            git.dependency().unwrap(),
            "\"acme\" = { git = \"https://x/y\", tag = \"v1\" }"
        );
        assert_eq!(Source::File("/a".into()).dependency(), None);
    }
}
