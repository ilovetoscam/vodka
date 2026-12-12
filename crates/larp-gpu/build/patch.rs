//! Applies `patches/*.patch` (unified diffs as `git diff` writes them) byte for byte: the
//! files and the patches are CRLF, and a line's ending is part of what must match. A hunk
//! is looked for where its header puts it, moved by as many lines as the hunk before it
//! was; when its lines are not there, at the nearest place after the hunk before where
//! they all are, as `git apply` does. No fuzz: every context and removed line must match
//! in full. Changes to files only: a patch that adds, deletes or renames one is refused.

/// The hunks a patch has for one file.
pub struct FilePatch<'a> {
    /// Its path in the SDK, as in `+++ b/<path>`.
    pub path: String,
    hunks: Vec<Hunk<'a>>,
}

struct Hunk<'a> {
    /// The `@@ … @@` line, for errors.
    header: String,
    /// Where the old lines start (0-based), by the header.
    at: usize,
    old: Vec<&'a [u8]>,
    new: Vec<&'a [u8]>,
}

/// Lines with their endings, the last one without when the text has none.
fn lines(text: &[u8]) -> Vec<&[u8]> {
    text.split_inclusive(|&b| b == b'\n').collect()
}

fn trimmed(line: &[u8]) -> String {
    String::from_utf8_lossy(line)
        .trim_end_matches(['\r', '\n'])
        .to_owned()
}

/// `-a,b` or `+c,d` (the count is 1 when left out).
fn range(field: &str, sign: char) -> Option<(usize, usize)> {
    let field = field.strip_prefix(sign)?;
    let (start, count) = field.split_once(',').unwrap_or((field, "1"));
    Some((start.parse().ok()?, count.parse().ok()?))
}

/// The files a patch changes, in its order. Text before the first `diff --git` is the
/// patch's description.
pub fn parse(text: &[u8]) -> Result<Vec<FilePatch<'_>>, String> {
    let all = lines(text);
    let mut files: Vec<FilePatch> = Vec::new();
    let mut i = all
        .iter()
        .position(|l| l.starts_with(b"diff --git "))
        .ok_or("no diff --git")?;
    while i < all.len() {
        let line = trimmed(all[i]);
        if line.starts_with("diff --git ") {
            let (mut old, mut new) = (None, None);
            i += 1;
            while i < all.len() && !all[i].starts_with(b"@@") && !all[i].starts_with(b"diff --git ")
            {
                let line = trimmed(all[i]);
                if let Some(path) = line.strip_prefix("--- a/") {
                    old = Some(path.to_owned());
                } else if let Some(path) = line.strip_prefix("+++ b/") {
                    new = Some(path.to_owned());
                } else if !line.starts_with("index ") {
                    // new/deleted file mode, rename, copy, mode change, /dev/null, binary.
                    return Err(format!("not a change to a file: {line}"));
                }
                i += 1;
            }
            match (old, new) {
                (Some(old), Some(new)) if old == new => files.push(FilePatch {
                    path: new,
                    hunks: Vec::new(),
                }),
                _ => return Err(format!("{line}: no matching ---/+++ paths")),
            }
        } else if line.starts_with("@@ ") {
            let file = files.last_mut().ok_or("a hunk before diff --git")?;
            let hunk = hunk(&all, &mut i)?;
            file.hunks.push(hunk);
        } else {
            return Err(format!("unexpected line: {line}"));
        }
    }
    files
        .iter()
        .find(|f| f.hunks.is_empty())
        .map_or(Ok(()), |f| Err(format!("{}: no hunks", f.path)))?;
    Ok(files)
}

/// The hunk whose header is `all[*i]`; leaves `*i` after it.
fn hunk<'a>(all: &[&'a [u8]], i: &mut usize) -> Result<Hunk<'a>, String> {
    let header = trimmed(all[*i]);
    let bad = || format!("bad hunk header: {header}");
    let mut fields = header.split(' ').skip(1);
    let (a, b) = fields.next().and_then(|f| range(f, '-')).ok_or_else(bad)?;
    let (_, d) = fields.next().and_then(|f| range(f, '+')).ok_or_else(bad)?;
    if fields.next() != Some("@@") {
        return Err(bad());
    }
    // An empty old side (`-a,0`) inserts after line a.
    let at = if b == 0 {
        a
    } else {
        a.checked_sub(1).ok_or_else(bad)?
    };
    let (mut old, mut new): (Vec<&[u8]>, Vec<&[u8]>) = (Vec::new(), Vec::new());
    // Which side the line before a `\ No newline` was on.
    let mut last = (false, false);
    *i += 1;
    while *i < all.len() {
        let line = all[*i];
        let (body, sides) = match line.first() {
            Some(b' ') if old.len() < b && new.len() < d => (&line[1..], (true, true)),
            Some(b'-') if old.len() < b => (&line[1..], (true, false)),
            Some(b'+') if new.len() < d => (&line[1..], (false, true)),
            Some(b'\\') if old.len() + new.len() > 0 => {
                // The line before has no newline in the file.
                for (side, on) in [(&mut old, last.0), (&mut new, last.1)] {
                    if on {
                        let end = side.last_mut().unwrap();
                        *end = end
                            .strip_suffix(b"\n")
                            .ok_or_else(|| format!("{header}: stray \\ line"))?;
                    }
                }
                *i += 1;
                continue;
            }
            _ if old.len() == b && new.len() == d => break,
            _ => {
                return Err(format!(
                    "{header}: line {} does not fit the hunk",
                    trimmed(line)
                ));
            }
        };
        if sides.0 {
            old.push(body);
        }
        if sides.1 {
            new.push(body);
        }
        last = sides;
        *i += 1;
    }
    if old.len() != b || new.len() != d {
        return Err(format!("{header}: cut short"));
    }
    Ok(Hunk {
        header,
        at,
        old,
        new,
    })
}

impl FilePatch<'_> {
    /// `file` with the hunks applied, or the hunk that did not match.
    pub fn apply(&self, file: &[u8]) -> Result<Vec<u8>, String> {
        let file = lines(file);
        let mut out: Vec<u8> = Vec::with_capacity(file.len() * 64);
        // The next line of `file` to copy, and how far the last hunk was from its header.
        let (mut next, mut offset) = (0usize, 0isize);
        for hunk in &self.hunks {
            let fits =
                |at: usize| at >= next && file.get(at..at + hunk.old.len()) == Some(&hunk.old[..]);
            let expected = hunk.at.saturating_add_signed(offset);
            let found = (0..=file.len())
                .flat_map(|d| {
                    [
                        expected.checked_add(d),
                        expected.checked_sub(d).filter(|_| d > 0),
                    ]
                })
                .flatten()
                .find(|&at| fits(at))
                .ok_or_else(|| format!("hunk {} does not match", hunk.header))?;
            offset = found as isize - hunk.at as isize;
            for line in &file[next..found] {
                out.extend_from_slice(line);
            }
            for line in &hunk.new {
                out.extend_from_slice(line);
            }
            next = found + hunk.old.len();
        }
        for line in &file[next..] {
            out.extend_from_slice(line);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    fn crlf(text: &str) -> Vec<u8> {
        text.replace('\n', "\r\n").into_bytes()
    }

    const FILE: &str = "one\ntwo\nthree\nfour\nfive\nsix\nseven\n";

    const PATCH: &str = "A description.\n\
        \n\
        diff --git a/Kits/x.h b/Kits/x.h\n\
        index 1111111..2222222 100644\n\
        --- a/Kits/x.h\n\
        +++ b/Kits/x.h\n\
        @@ -2,3 +2,4 @@ one\n \
        two\n\
        -three\n\
        +THREE\n\
        +three and a half\n \
        four\n\
        @@ -6,2 +7,2 @@ five\n \
        six\n\
        -seven\n\
        +SEVEN\n";

    const PATCHED: &str = "one\ntwo\nTHREE\nthree and a half\nfour\nfive\nsix\nSEVEN\n";

    #[test]
    fn crlf_context() {
        let patch = crlf(PATCH);
        let files = parse(&patch).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, "Kits/x.h");
        assert_eq!(files[0].apply(&crlf(FILE)).unwrap(), crlf(PATCHED));
    }

    #[test]
    fn line_endings_must_match() {
        // An LF file does not take a CRLF patch.
        let patch = crlf(PATCH);
        assert!(parse(&patch).unwrap()[0].apply(FILE.as_bytes()).is_err());
    }

    #[test]
    fn context_mismatch_fails() {
        let patch = crlf(PATCH);
        let file = crlf(&FILE.replace("four", "FOUR"));
        let error = parse(&patch).unwrap()[0].apply(&file).unwrap_err();
        assert!(error.contains("@@ -2,3 +2,4 @@"), "{error}");
    }

    #[test]
    fn offset_hunks() {
        // Lines an earlier patch put above the hunks move them down: they still apply,
        // the second found from where the first was.
        let patch = crlf(PATCH);
        let shifted = format!("zero\nhalf\n{FILE}");
        let out = parse(&patch).unwrap()[0].apply(&crlf(&shifted)).unwrap();
        assert_eq!(out, crlf(&format!("zero\nhalf\n{PATCHED}")));
        // And lines it took away move them up.
        let shorter = FILE.strip_prefix("one\n").unwrap();
        let out = parse(&patch).unwrap()[0].apply(&crlf(shorter)).unwrap();
        assert_eq!(out, crlf(PATCHED.strip_prefix("one\n").unwrap()));
    }

    #[test]
    fn no_newline_at_end_of_file() {
        let patch = "diff --git a/k.h b/k.h\n--- a/k.h\n+++ b/k.h\n@@ -2,2 +2,3 @@\n \
            b\r\n\
            -c\n\
            \\ No newline at end of file\n\
            +c\r\n\
            +d\n\
            \\ No newline at end of file\n";
        let files = parse(patch.as_bytes()).unwrap();
        assert_eq!(files[0].apply(b"a\r\nb\r\nc").unwrap(), b"a\r\nb\r\nc\r\nd");
        // The old side ends without a newline: a file that has one does not match.
        assert!(files[0].apply(b"a\r\nb\r\nc\r\n").is_err());
    }

    #[test]
    fn only_changes_to_files() {
        for header in [
            "new file mode 100644",
            "deleted file mode 100644",
            "rename from k.h",
        ] {
            let patch = format!(
                "diff --git a/k.h b/k.h\n{header}\n--- a/k.h\n+++ b/k.h\n@@ -1 +1 @@\n-a\n+b\n"
            );
            assert!(parse(patch.as_bytes()).is_err(), "{header}");
        }
        let patch = "diff --git a/k.h b/k.h\n--- /dev/null\n+++ b/k.h\n@@ -0,0 +1 @@\n+a\n";
        assert!(parse(patch.as_bytes()).is_err());
    }

    #[test]
    fn short_hunk_fails() {
        let patch = "diff --git a/k.h b/k.h\n--- a/k.h\n+++ b/k.h\n@@ -1,3 +1,3 @@\n a\n-b\n+c\n";
        assert!(parse(patch.as_bytes()).is_err());
    }
}
