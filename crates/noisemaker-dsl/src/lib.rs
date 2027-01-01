//! The Polymorphic DSL of the Noisemaker rendering engine.
//!
//! A stage-by-stage port of the reference frontend (`shaders/src/lang/` and the
//! graph-building half of `shaders/src/runtime/`):
//!
//! `lex → parse → validate → expand → allocate_resources → compile_graph`
//!
//! Every stage produces the same data the reference produces (see [`value::Value`]),
//! so each one is checked against the reference's own output over the parity corpus
//! (`parity/check_frontend.mjs`).
//!
//! The rest of the reference's public entry point (`shaders/src/index.js`) that
//! needs no GPU is here too: the registries ([`Registry`]: effects, ops,
//! starter ops, enums, namespaces with [`tags`]' registration rules, and
//! user-defined Portable effects, [`portable`]), the `Effect` constructor and
//! parameter categories ([`effect`]), the `renderer/canvas.js` helpers
//! ([`canvas`]), the cosine palettes ([`palettes`]), the block categories
//! ([`constants`]), effect strings and manifest queries ([`strings`]),
//! [`compile`], [`VERSION`] and [`PHASE`] (`parity/check_api.mjs` and
//! `parity/check_portable.mjs` gate them against the reference).

pub mod canvas;
pub mod compiler;
pub mod constants;
pub mod diagnostics;
pub mod discrete_int;
pub mod draws;
pub mod effect;
pub mod effect_validator;
pub mod error;
pub mod error_formatter;
pub mod expander;
pub mod js;
pub mod jsmath;
pub mod legacy_edition;
pub mod lexer;
pub mod migration;
pub mod palette;
pub mod palettes;
pub mod parser;
pub mod portable;
pub mod program_state;
pub mod registry;
pub mod resources;
pub mod shaders_pragma;
pub mod strings;
pub mod tagged;
pub mod tags;
pub mod tiling_spec;
pub mod transform;
pub mod unparser;
pub mod validator;
pub mod value;

#[cfg(test)]
mod arg_comment_tests;

#[cfg(test)]
mod block_comment_surface_range_tests;

#[cfg(test)]
mod bom_tests;

#[cfg(test)]
mod arrow_function_lexing_tests;

#[cfg(test)]
mod color_precision_tests;
#[cfg(test)]
mod cr_comment_tests;
#[cfg(test)]
mod inline_block_comment_tests;
#[cfg(test)]
mod object_literal_tests;

#[cfg(test)]
mod surface_diagnostics_tests;

#[cfg(test)]
mod surface_target_validation_tests;

#[cfg(test)]
mod gap064_partial_call_blend_tex;

#[cfg(test)]
mod hex_color_literal_tests;

#[cfg(test)]
mod hex_color_vec_tests;

#[cfg(test)]
mod let_non_effect_shadowing;

#[cfg(test)]
mod lexer_surface_ident_tests;

#[cfg(test)]
mod number_literal_edge_tests;

#[cfg(test)]
mod search_render_directives_tests;

#[cfg(test)]
mod operator_precedence_2x_tests;

#[cfg(test)]
mod array_literal_edge_tests;

#[cfg(test)]
mod skipped_inline_starters;

#[cfg(test)]
mod top_level_directive_tests;

#[cfg(test)]
mod header_directive_tests;

#[cfg(test)]
mod migration_directive_tests;

#[cfg(test)]
mod volume_copy_atlas_preservation;

#[cfg(test)]
mod zero_dim_tests;

pub use error::JsError;
pub use registry::Registry;
pub use value::{Object, Value};

/// `VERSION` of the reference engine's public entry point
/// (`shaders/src/index.js`).
pub const VERSION: &str = "0.1.0";

/// `PHASE` of the reference engine's public entry point.
pub const PHASE: u32 = 4;

/// `compile(src)` of `lang/index.js`: `validate(parse(lex(src)))`, the
/// validated program (`{plans, diagnostics, render, ...}`), with `search`
/// directives checked against `registry`'s namespaces.
pub fn compile(src: &str, registry: &Registry) -> Result<Value, JsError> {
    compile_with_options(src, &parser::ParseOptions::default(), registry)
}

/// `compile(src, options)`: [`compile`] with the parser options the
/// reference passes through to `parse(tokens, options)`.
pub fn compile_with_options(
    src: &str,
    options: &parser::ParseOptions,
    registry: &Registry,
) -> Result<Value, JsError> {
    compile_with_diagnostics(src, options, registry).map_err(JsError::from)
}

fn compile_with_diagnostics(
    src: &str,
    options: &parser::ParseOptions,
    registry: &Registry,
) -> Result<Value, lexer::DiagnosticError> {
    let tokens = lexer::lex_with_diagnostics(src)?;
    let ast = parser::parse_with_options(&tokens, registry, options)?;
    validator::validate(&ast, registry).map_err(lexer::DiagnosticError::plain)
}

/// The frontend stages that `nm-render dump` and the parity gate compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Tokens,
    Ast,
    Validated,
    Expanded,
    Graph,
}

impl Stage {
    pub const ALL: [Stage; 5] = [
        Stage::Tokens,
        Stage::Ast,
        Stage::Validated,
        Stage::Expanded,
        Stage::Graph,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::Tokens => "tokens",
            Stage::Ast => "ast",
            Stage::Validated => "validated",
            Stage::Expanded => "expanded",
            Stage::Graph => "graph",
        }
    }

    pub fn from_name(name: &str) -> Option<Stage> {
        Stage::ALL.into_iter().find(|s| s.name() == name)
    }

    /// The stage whose reference output `--isolated` feeds to this stage.
    pub fn previous(self) -> Option<Stage> {
        match self {
            Stage::Tokens => None,
            Stage::Ast => None,
            Stage::Validated => Some(Stage::Ast),
            Stage::Expanded => Some(Stage::Validated),
            Stage::Graph => Some(Stage::Validated),
        }
    }
}

/// Run the frontend from source through `stage` and return that stage's output as
/// the reference oracle serializes it (`tools/reference-oracle.mjs`).
pub fn run_stage(stage: Stage, src: &str, registry: &Registry) -> Result<Value, JsError> {
    if stage == Stage::Graph {
        return compiler::dump_graph(src, registry);
    }
    let tokens = lexer::lex(src)?;
    if stage == Stage::Tokens {
        return Ok(lexer::tokens_to_value(&tokens));
    }
    let ast = parser::parse_with_registry(&tokens, registry)?;
    if stage == Stage::Ast {
        return Ok(ast);
    }
    run_stage_from(stage, Stage::Ast, ast, src, registry)
}

/// Run `stage` on `input`, the output of stage `from`, for the program `src`. This
/// checks one stage in isolation against the reference's output of the stage
/// before it (`nm-render dump --isolated`).
pub fn run_stage_from(
    stage: Stage,
    from: Stage,
    input: Value,
    src: &str,
    registry: &Registry,
) -> Result<Value, JsError> {
    match (from, stage) {
        (Stage::Ast, Stage::Validated) => validator::validate(&input, registry),
        (Stage::Ast, Stage::Expanded) => {
            let validated = validator::validate(&input, registry)?;
            expander::expand_to_value(&validated, registry)
        }
        (Stage::Ast, Stage::Graph) => {
            let validated = validator::validate(&input, registry)?;
            compiler::dump_graph_from_validated(src, &validated, registry)
        }
        (Stage::Validated, Stage::Expanded) => expander::expand_to_value(&input, registry),
        (Stage::Validated, Stage::Graph) => {
            compiler::dump_graph_from_validated(src, &input, registry)
        }
        (from, to) => Err(JsError::error(format!(
            "cannot run stage {} from stage {}",
            to.name(),
            from.name()
        ))),
    }
}

#[cfg(test)]
mod feedback_read_tests;

#[cfg(test)]
mod reserved_identifier_isolation;

#[cfg(test)]
mod reserved_keyword_boundaries;

#[cfg(test)]
mod multi_output_clear_tests;

#[cfg(test)]
mod write_read_surface_refs_tests;

#[cfg(test)]
mod nested_delimiter_tests;

#[cfg(test)]
mod subchain_argument_form_tests;

#[cfg(test)]
mod dsl_echo_call_form_tests;

#[cfg(test)]
mod control_flow_2x_tests;

#[cfg(test)]
mod output_surface_range_2x_tests;

#[cfg(test)]
mod frontend_parity_2x_tests;

#[cfg(test)]
mod scene_scatter_2x_tests;

#[cfg(test)]
mod scene_transparency_nonsolid_2x_tests;

#[cfg(test)]
mod multiline_chain_tests;
