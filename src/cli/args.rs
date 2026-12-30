//
// Project : RustED (风荷)
// File    : src/cli/args.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the command line of the executable: `--key value` pairs
//           checked against the keys a command takes
//

/// The type of the value of a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `true` or `false`.
    Bool,

    /// A signed integer.
    Int,

    /// A finite floating point number.
    Float,

    /// A text.
    Text,

    /// Texts separated by commas, none for an empty text.
    List,
}

/// The value of a key on the command line.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// A flag.
    Bool(bool),

    /// A signed integer.
    Int(i64),

    /// A finite floating point number.
    Float(f64),

    /// A text.
    Text(String),

    /// Texts.
    List(Vec<String>),
}

/// A key a program takes: its name without the leading `--`, the type of
/// its value, its default as written on the command line (`None` for a
/// key that must be given) and a line of help.
#[derive(Clone, Copy, Debug)]
pub struct Key {
    /// The name, without the leading `--`.
    pub name: &'static str,

    /// The type of the value.
    pub kind: Kind,

    /// The default as written on the command line; `None` when the key
    /// must be given.
    pub default: Option<&'static str>,

    /// A line of help.
    pub help: &'static str,
}

/// The values of the keys of a program, by `parse`.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The value of every key.
    values: Vec<(&'static str, Value)>,
}

impl Settings {
    /// The value of the key.
    fn value(&self, name: &str) -> Result<&Value, String> {
        self.values
            .iter()
            .find(|(found, _)| *found == name)
            .map(|(_, value)| value)
            .ok_or_else(|| format!("no key {name}"))
    }

    /// The flag of the key.
    ///
    /// # Errors
    /// Returns the key that is not one of the program or whose value is
    /// not a flag.
    pub fn flag(&self, name: &str) -> Result<bool, String> {
        match self.value(name)? {
            Value::Bool(found) => Ok(*found),
            value => Err(format!("the key {name} is {value:?}, not a flag")),
        }
    }

    /// The integer of the key.
    ///
    /// # Errors
    /// Returns the key that is not one of the program or whose value is
    /// not an integer.
    pub fn integer(&self, name: &str) -> Result<i64, String> {
        match self.value(name)? {
            Value::Int(found) => Ok(*found),
            value => Err(format!("the key {name} is {value:?}, not an integer")),
        }
    }

    /// The integer of the key, at least `least`.
    ///
    /// # Errors
    /// Returns the key that is not one of the program, whose value is
    /// not an integer or is below `least`.
    pub fn at_least(&self, name: &str, least: i64) -> Result<usize, String> {
        let found = self.integer(name)?;
        if found < least {
            return Err(format!("--{name} is at least {least}, got {found}"));
        }
        Ok(found as usize)
    }

    /// The number of the key.
    ///
    /// # Errors
    /// Returns the key that is not one of the program or whose value is
    /// not a floating point number.
    pub fn real(&self, name: &str) -> Result<f64, String> {
        match self.value(name)? {
            Value::Float(found) => Ok(*found),
            value => Err(format!("the key {name} is {value:?}, not a number")),
        }
    }

    /// The text of the key.
    ///
    /// # Errors
    /// Returns the key that is not one of the program or whose value is
    /// not a text.
    pub fn text(&self, name: &str) -> Result<&str, String> {
        match self.value(name)? {
            Value::Text(found) => Ok(found),
            value => Err(format!("the key {name} is {value:?}, not a text")),
        }
    }

    /// The texts of the key.
    ///
    /// # Errors
    /// Returns the key that is not one of the program or whose value is
    /// not a list.
    pub fn list(&self, name: &str) -> Result<&[String], String> {
        match self.value(name)? {
            Value::List(found) => Ok(found),
            value => Err(format!("the key {name} is {value:?}, not a list")),
        }
    }

    /// The numbers of the texts of the key.
    ///
    /// # Errors
    /// Returns the key that is not one of the program, whose value is
    /// not a list or holds a text that is not a number.
    pub fn reals(&self, name: &str) -> Result<Vec<f64>, String> {
        self.list(name)?
            .iter()
            .map(|text| {
                text.parse::<f64>()
                    .map_err(|_| format!("the value {text:?} of the key --{name} is not a number"))
            })
            .collect()
    }
}

/// A key of the type `kind`.
pub const fn key(
    name: &'static str,
    kind: Kind,
    default: Option<&'static str>,
    help: &'static str,
) -> Key {
    Key {
        name,
        kind,
        default,
        help,
    }
}

/// The text read as the type of the key.
fn read(key: &Key, text: &str) -> Result<Value, String> {
    let refuse = |what: &str| format!("the value {text:?} of the key --{} is not {what}", key.name);
    match key.kind {
        Kind::Bool => match text {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            _ => Err(refuse("`true` or `false`")),
        },
        Kind::Int => text
            .parse::<i64>()
            .map(Value::Int)
            .map_err(|_| refuse("an integer")),
        Kind::Float => match text.parse::<f64>() {
            Ok(found) if found.is_finite() => Ok(Value::Float(found)),
            _ => Err(refuse("a finite number")),
        },
        Kind::Text => Ok(Value::Text(text.to_owned())),
        Kind::List => {
            // the empty text is the empty list
            if text.is_empty() {
                return Ok(Value::List(Vec::new()));
            }
            let parts: Vec<&str> = text.split(',').map(str::trim).collect();
            if parts.iter().any(|part| part.is_empty()) {
                return Err(refuse("a list without an empty entry"));
            }
            Ok(Value::List(parts.into_iter().map(str::to_owned).collect()))
        }
    }
}

/// The values of the `keys` on the command line `args`, the name of the
/// program left out: every argument is a key `--name` followed by its
/// value, the ones not given take their default. A key that is not
/// taken, given twice, without a value or with a value of another type,
/// an argument that is not a key and a key that must be given and is not
/// are refused. `--help` gives `None`: the caller prints `usage`.
pub fn parse(keys: &[Key], args: &[String]) -> Result<Option<Settings>, String> {
    let mut found: Vec<Option<Value>> = vec![None; keys.len()];
    let mut position = 0;
    while position < args.len() {
        let arg = &args[position];
        if arg == "--help" {
            return Ok(None);
        }
        let Some(name) = arg.strip_prefix("--") else {
            return Err(format!(
                "an argument is a key and starts with `--`, got {arg}"
            ));
        };
        let Some((index, key)) = keys.iter().enumerate().find(|(_, key)| key.name == name) else {
            return Err(format!("the key {arg} is not taken"));
        };
        if found[index].is_some() {
            return Err(format!("the key {arg} is given twice"));
        }
        let Some(value) = args.get(position + 1) else {
            return Err(format!("the key {arg} has no value"));
        };
        if value.starts_with("--") {
            return Err(format!("the key {arg} has no value, {value} is a key"));
        }
        found[index] = Some(read(key, value)?);
        position += 2;
    }
    // the keys given, then the defaults; a key that must be given
    let mut values = Vec::with_capacity(keys.len());
    for (key, value) in keys.iter().zip(found) {
        let value = match (value, key.default) {
            (Some(value), _) => value,
            (None, Some(default)) => read(key, default)?,
            (None, None) => return Err(format!("the key --{} must be given", key.name)),
        };
        values.push((key.name, value));
    }
    Ok(Some(Settings { values }))
}

/// The usage of a program that takes the `keys`: its name, the `about`
/// line, and every key with the type of its value, its default or the
/// obligation to give it, and its help.
pub fn usage(program: &str, keys: &[Key], about: &str) -> String {
    let mut out = format!("usage: {program} --key value ...\n\n{about}\n\n");
    for key in keys {
        let kind = match key.kind {
            Kind::Bool => "true|false",
            Kind::Int => "int",
            Kind::Float => "float",
            Kind::Text => "text",
            Kind::List => "text,text,...",
        };
        let default = match key.default {
            // the empty list, an optional one
            Some(default) if default.is_empty() && key.kind == Kind::List => {
                "default none".to_owned()
            }
            Some(default) => format!("default {default}"),
            None => "required".to_owned(),
        };
        out.push_str(&format!(
            "  --{} <{kind}>  ({default})  {}\n",
            key.name, key.help
        ));
    }
    out.push_str("\n  --help  this text\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEYS: &[Key] = &[
        key("flag", Kind::Bool, Some("false"), "a flag"),
        key("count", Kind::Int, Some("3"), "a count"),
        key("scale", Kind::Float, None, "a number that must be given"),
        key("name", Kind::Text, Some("atom"), "a text"),
        key("list", Kind::List, Some("a,b"), "texts"),
        key("none", Kind::List, Some(""), "an optional list"),
    ];

    /// The command line of the texts.
    fn line(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| (*arg).to_owned()).collect()
    }

    /// `KEYS` parsed from the texts.
    fn parsed(args: &[&str]) -> Result<Option<Settings>, String> {
        parse(KEYS, &line(args))
    }

    /// Every type is read, a list around its commas.
    #[test]
    fn every_type_is_read() {
        let settings = parsed(&[
            "--flag", "true", "--count", "-7", "--scale", "-1.5e2", "--name", "dimer", "--list",
            "x, y,z",
        ])
        .expect("the command line")
        .expect("settings");
        assert!(settings.flag("flag").expect("a flag"));
        assert_eq!(settings.integer("count").expect("an integer"), -7);
        assert_eq!(settings.real("scale").expect("a number"), -150.0);
        assert_eq!(settings.text("name").expect("a text"), "dimer");
        assert_eq!(
            settings.list("list").expect("a list").to_vec(),
            vec!["x", "y", "z"]
        );
    }

    /// The defaults fill the keys that are not given.
    #[test]
    fn the_defaults_fill_what_is_not_given() {
        let settings = parsed(&["--scale", "2"])
            .expect("the command line")
            .expect("settings");
        assert!(!settings.flag("flag").expect("a flag"));
        assert_eq!(settings.integer("count").expect("an integer"), 3);
        assert_eq!(settings.real("scale").expect("a number"), 2.0);
        assert_eq!(settings.text("name").expect("a text"), "atom");
        assert_eq!(
            settings.list("list").expect("a list").to_vec(),
            vec!["a", "b"]
        );
        // a key of the defaults given on the command line keeps its value
        let settings = parsed(&["--scale", "2", "--count", "0"])
            .expect("the command line")
            .expect("settings");
        assert_eq!(settings.integer("count").expect("an integer"), 0);
    }

    /// `--help` gives no settings and the usage names every key.
    #[test]
    fn help_gives_no_settings_and_the_usage_names_every_key() {
        assert_eq!(parsed(&["--help"]), Ok(None));
        assert_eq!(parsed(&["--scale", "1", "--help"]), Ok(None));
        let text = usage("program", KEYS, "about the program");
        assert!(text.starts_with("usage: program --key value ...\n\nabout the program\n\n"));
        assert!(text.contains("  --flag <true|false>  (default false)  a flag\n"));
        assert!(text.contains("  --count <int>  (default 3)  a count\n"));
        assert!(text.contains("  --scale <float>  (required)  a number that must be given\n"));
        assert!(text.contains("  --name <text>  (default atom)  a text\n"));
        assert!(text.contains("  --list <text,text,...>  (default a,b)  texts\n"));
        assert!(text.contains("  --none <text,text,...>  (default none)  an optional list\n"));
        assert!(text.ends_with("\n  --help  this text\n"));
    }

    /// The empty text is the empty list, the default of an optional list
    /// and on the command line; an entry left empty is still refused.
    #[test]
    fn the_empty_text_is_the_empty_list() {
        let settings = parsed(&["--scale", "1"])
            .expect("the command line")
            .expect("settings");
        assert!(settings.list("none").expect("a list").is_empty());
        let settings = parsed(&["--scale", "1", "--none", ""])
            .expect("the command line")
            .expect("settings");
        assert!(settings.list("none").expect("a list").is_empty());
    }

    /// What cannot be taken is refused.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        for args in [
            vec!["--flag"],
            vec!["--flag", "--count", "3"],
            vec!["--nope", "1"],
            vec!["--count", "1", "--count", "2"],
            vec!["3"],
            vec![],
            vec!["--flag", "yes"],
            vec!["--count", "1.5"],
            vec!["--scale", "word"],
            vec!["--scale", "inf"],
            vec!["--scale", "nan"],
            vec!["--list", "a,,b"],
            vec!["--list", " "],
        ] {
            assert!(parsed(&args).is_err(), "{args:?}");
        }
    }

    /// A key that is not one of the program, or of another type, is
    /// refused by the accessors.
    #[test]
    fn a_key_of_another_type_is_refused() {
        let settings = parsed(&["--scale", "1"])
            .expect("the command line")
            .expect("settings");
        assert!(settings.integer("scale").is_err());
        assert!(settings.real("count").is_err());
        assert!(settings.text("flag").is_err());
        assert!(settings.list("name").is_err());
        assert!(settings.flag("list").is_err());
        assert!(settings.real("nope").is_err());
    }
}
