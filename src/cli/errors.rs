//
// Project : RustED (风荷)
// File    : src/cli/errors.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the message of an error of the library on the command line
//

/// The message of an error of the library.
pub(super) fn message(error: rusted::error::Error) -> String {
    error.to_string()
}
