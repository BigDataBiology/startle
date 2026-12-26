//! Shell completion scripts (`startle completions`), generated from the clap
//! definition of the CLI, so that they always match its options.

use std::fmt::Write;

use clap::builder::PossibleValue;
use clap::{Arg, Command, ValueEnum, ValueHint};
use clap_complete::aot;

#[derive(Clone, Copy, ValueEnum)]
pub enum Shell {
    Bash,
    Fish,
    Luish,
    Zsh,
}

/// The completion script of `cmd` for `shell`.
pub fn script(shell: Shell, mut cmd: Command) -> Vec<u8> {
    let name = cmd.get_name().to_string();
    let mut out = Vec::new();
    match shell {
        Shell::Bash => aot::generate(aot::Bash, &mut cmd, name, &mut out),
        Shell::Fish => aot::generate(aot::Fish, &mut cmd, name, &mut out),
        Shell::Zsh => aot::generate(aot::Zsh, &mut cmd, name, &mut out),
        Shell::Luish => {
            cmd.build();
            out = luish(&cmd).into_bytes();
        }
    }
    out
}

/// A luish extension (in Rhai) that describes the command to the completion
/// engine of luish's standard plugin `std.completion`, as a "spec" (see
/// "Reusing std's completion engine" in luish's `docs/extensions.md`).
fn luish(cmd: &Command) -> String {
    let name = cmd.get_name();
    let mut spec = String::new();
    luish_spec(cmd, 1, &mut spec);
    format!(
        "// Completion of {name} for luish, written by `{name} completions luish`.\n\
         // It needs luish's standard plugin std.completion.\n\
         \n\
         // (not `join`, which older versions of luish do not have)\n\
         fn table(rows) {{\n    \
             let text = \"\";\n    \
             for row in rows {{\n        text += row + \"\\n\";\n    }}\n    \
             text\n\
         }}\n\
         \n\
         fn spec() {{\n    {spec}\n}}\n\
         \n\
         sh::completer({}, |words, i| {{\n    \
             import \"@std/completion/lib\" as lib;\n    \
             lib::complete(spec(), words, i)\n\
         }});\n",
        quote(name)
    )
}

/// The spec of `cmd`, a Rhai map, inside `depth` levels of indentation.
fn luish_spec(cmd: &Command, depth: usize, out: &mut String) {
    let pad = "    ".repeat(depth);
    // A table of options or subcommands: one per line, names and description.
    let table = |out: &mut String, field: &str, rows: &[String]| {
        writeln!(out, "{pad}    {field}: table([").unwrap();
        for row in rows {
            writeln!(out, "{pad}        {},", quote(row)).unwrap();
        }
        writeln!(out, "{pad}    ]),").unwrap();
    };
    let text = |help: Option<&clap::builder::StyledStr>| help.map(|h| h.to_string()).unwrap_or_default();

    out.push_str("#{\n");
    let (mut opts, mut values) = (Vec::new(), Vec::new());
    for arg in cmd.get_arguments().filter(|a| !a.is_positional() && !a.is_hide_set()) {
        let short = arg.get_short_and_visible_aliases().unwrap_or_default();
        let long = arg.get_long_and_visible_aliases().unwrap_or_default();
        let names: Vec<String> =
            short.iter().map(|c| format!("-{c}")).chain(long.iter().map(|l| format!("--{l}"))).collect();
        let mut row = names.join(", ");
        if arg.get_action().takes_values() {
            let value_name = arg.get_value_names().and_then(|v| v.first()).map_or("VALUE", |v| v.as_str());
            write!(row, " <{value_name}>").unwrap();
            values.push(format!("{}: {}", quote(&names[0]), luish_kind(arg)));
        }
        opts.push(format!("{row}  {}", text(arg.get_help())));
    }
    table(out, "opts", &opts);
    if !values.is_empty() {
        writeln!(out, "{pad}    values: #{{").unwrap();
        for v in values {
            writeln!(out, "{pad}        {v},").unwrap();
        }
        writeln!(out, "{pad}    }},").unwrap();
    }

    let subs: Vec<&Command> = cmd.get_subcommands().filter(|s| !s.is_hide_set()).collect();
    if subs.is_empty() {
        // The last kind is that of all further arguments.
        let mut kinds: Vec<String> = cmd.get_positionals().map(luish_kind).collect();
        let repeats = cmd.get_positionals().last().and_then(Arg::get_num_args).is_some_and(|n| n.max_values() > 1);
        if !repeats {
            kinds.push(quote("none"));
        }
        writeln!(out, "{pad}    args: [{}],", kinds.join(", ")).unwrap();
    } else {
        let rows: Vec<String> = subs.iter().map(|s| format!("{}  {}", s.get_name(), text(s.get_about()))).collect();
        table(out, "commands", &rows);
        writeln!(out, "{pad}    help_subcommand: true,").unwrap();
        writeln!(out, "{pad}    subs: #{{").unwrap();
        for sub in subs.iter().filter(|s| s.get_name() != "help") {
            write!(out, "{pad}        {}: ", quote(sub.get_name())).unwrap();
            luish_spec(sub, depth + 2, out);
            out.push_str(",\n");
        }
        writeln!(out, "{pad}    }},").unwrap();
    }
    write!(out, "{pad}}}").unwrap();
}

/// What the value of `arg` completes to: its possible values, files or
/// directories, or nothing.
fn luish_kind(arg: &Arg) -> String {
    let possible: Vec<PossibleValue> = arg.get_possible_values().into_iter().filter(|v| !v.is_hide_set()).collect();
    if !possible.is_empty() {
        let candidate = |v: &PossibleValue| match v.get_help() {
            Some(help) => format!("#{{value: {}, desc: {}}}", quote(v.get_name()), quote(&help.to_string())),
            None => quote(v.get_name()),
        };
        return format!("[{}]", possible.iter().map(candidate).collect::<Vec<_>>().join(", "));
    }
    quote(match arg.get_value_hint() {
        ValueHint::AnyPath | ValueHint::FilePath => "files",
        ValueHint::DirPath => "dirs",
        _ => "none",
    })
}

/// A Rhai string literal, on one line.
fn quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', " "))
}
