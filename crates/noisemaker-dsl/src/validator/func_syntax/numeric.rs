use crate::js::string_to_number;
use crate::value::Object;

use super::{MAX_DEPTH, NK, NodeId, Parser, SCOPE_FUNCTION, Tk};

type MathFunction = fn(&str, f64) -> Option<f64>;

/// Evaluate scalar arithmetic against the current frame's uniforms.
///
/// Other syntax has no numeric result. Calls are restricted to the supplied
/// Math operations, so no authored JavaScript is executed as code.
pub fn evaluate_numeric_expression(
    source: &str,
    globals: &Object,
    math: MathFunction,
) -> Option<f64> {
    let mut parser = Parser::new(source.encode_utf16().collect());
    parser.enter_scope(SCOPE_FUNCTION);
    parser.next_token().ok()?;
    let root = parser.parse_expression(0, None).ok()?;
    if parser.tok.ty != Tk::Eof {
        return None;
    }
    evaluate(&parser, root, globals, math, 0)
}

fn evaluate(
    parser: &Parser,
    id: NodeId,
    globals: &Object,
    math: MathFunction,
    depth: i32,
) -> Option<f64> {
    if depth >= MAX_DEPTH {
        return None;
    }
    let node = parser.nd(id);
    let operand = |child| evaluate(parser, child, globals, math, depth + 1);
    match node.kind {
        NK::Literal => {
            let text =
                String::from_utf16(&parser.src[node.start as usize..node.end as usize]).ok()?;
            Some(string_to_number(&text.replace('_', "")))
        }
        NK::Ident => {
            let value = globals.get_or_undefined(&node.name);
            if node.name == "seed" && value.is_nullish() {
                Some(0.0)
            } else {
                value.as_f64()
            }
        }
        NK::Unary => {
            let value = operand(node.a)?;
            match node.name.as_str() {
                "+" => Some(value),
                "-" => Some(-value),
                _ => None,
            }
        }
        NK::Binary => {
            let left = operand(node.a)?;
            let right = operand(node.b)?;
            match node.name.as_str() {
                "+" => Some(left + right),
                "-" => Some(left - right),
                "*" => Some(left * right),
                "/" => Some(left / right),
                "%" => Some(left % right),
                _ => None,
            }
        }
        NK::Call if !node.optional => {
            let [arg] = node.list.as_slice() else {
                return None;
            };
            let callee = parser.nd(node.a);
            if callee.kind != NK::Member || callee.computed || callee.optional {
                return None;
            }
            let object = parser.nd(callee.a);
            if object.kind != NK::Ident || object.name != "Math" || globals.contains_key("Math") {
                return None;
            }
            math(&parser.nd(callee.b).name, operand(*arg)?)
        }
        _ => None,
    }
}
