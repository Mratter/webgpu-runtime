use super::*;
use crate::ir::{Binary, Instruction, Unary};
use crate::tensor::broadcast;

fn elementwise(op: &Op) -> bool {
    matches!(op, Op::Unary(..) | Op::Binary(_))
        && !matches!(
            op,
            Op::Unary(Unary::Erf, ..) | Op::Binary(Binary::Mod { fmod: false })
        )
}

/// Extend a single-use expression while its output grid and binding limit stay fixed.
pub(super) fn chain<'a>(
    gpu: &Gpu,
    first: &'a Instruction,
    mut following: std::iter::Peekable<std::slice::Iter<'a, Instruction>>,
    values: &HashMap<&String, Value>,
    readers: &HashMap<&String, usize>,
) -> Result<Option<(Value, Vec<&'a Instruction>)>> {
    if let Op::Conv(spec) = &first.op {
        let Some(bn) = following.next() else {
            return Ok(None);
        };
        let Op::BatchNorm {
            epsilon,
            train: false,
            ..
        } = &bn.op
        else {
            return Ok(None);
        };
        if readers.get(&first.outputs[0]) != Some(&1)
            || first.outputs[0] != bn.inputs[0]
            || bn.outputs.len() != 1
            || first.inputs.len() + bn.inputs.len() - 1
                >= gpu.device.limits().max_storage_buffers_per_shader_stage as usize
        {
            return Ok(None);
        }
        let conv = first.inputs.iter().map(|n| &values[n]).collect::<Vec<_>>();
        let params = bn.inputs[1..]
            .iter()
            .map(|n| &values[n])
            .collect::<Vec<_>>();
        if conv.iter().chain(&params).any(|v| v.dtype != 1) {
            return Ok(None);
        }
        let mut nodes = vec![first, bn];
        if readers.get(&bn.outputs[0]) == Some(&1)
            && let Some(next) = following.next()
            && matches!(next.op, Op::Unary(Unary::Relu, ..))
            && next.inputs[0] == bn.outputs[0]
        {
            nodes.push(next);
        }
        let out = crate::wgsl::spatial(
            gpu,
            &conv,
            spec,
            None,
            false,
            Some((&params, *epsilon, nodes.len() == 3)),
        )?;
        return Ok(Some((out, nodes)));
    }
    if !elementwise(&first.op)
        || readers.get(&first.outputs[0]) != Some(&1)
        || !following
            .clone()
            .next()
            .is_some_and(|n| elementwise(&n.op) && n.inputs.contains(&first.outputs[0]))
        || first.inputs.iter().all(|n| values[n].known.is_some())
    {
        return Ok(None);
    }
    let mut shape = values[&first.inputs[0]].shape.clone();
    if first.inputs.len() == 2 {
        shape = broadcast(&shape, &values[&first.inputs[1]].shape)?;
    }
    let mut bindings = Vec::<&String>::new();
    let mut nodes = Vec::<&Instruction>::new();
    let mut body = String::from("var value=0.;");
    for n in std::iter::once(first).chain(following) {
        let previous = nodes.last().map(|p| &p.outputs[0]);
        if !elementwise(&n.op) || previous.is_some_and(|p| !n.inputs.contains(p)) {
            break;
        }
        let old_len = bindings.len();
        let mut inputs = Vec::new();
        for name in &n.inputs {
            if Some(name) == previous {
                inputs.push("value".into());
                continue;
            }
            let v = &values[name];
            if v.dtype != 1 || broadcast(&shape, &v.shape)? != shape {
                break;
            }
            let j = if let Some(j) = bindings.iter().position(|&b| b == name) {
                j
            } else {
                if bindings.len() + 1
                    >= gpu.device.limits().max_storage_buffers_per_shader_stage as usize
                {
                    break;
                }
                bindings.push(name);
                bindings.len() - 1
            };
            inputs.push(format!(
                "a{j}[{}]",
                crate::wgsl::index(&v.shape, &shape, "i")?
            ));
        }
        if inputs.len() != n.inputs.len() {
            bindings.truncate(old_len);
            break;
        }
        crate::wgsl::chain_statement(&n.op, &inputs, &mut body)?;
        nodes.push(n);
        if readers.get(&n.outputs[0]) != Some(&1) {
            break;
        }
    }
    if nodes.len() < 2 {
        return Ok(None);
    }
    body.push_str("dst[i]=value;");
    let args = bindings.iter().map(|n| &values[n]).collect::<Vec<_>>();
    Ok(Some((gpu.dispatch(&args, shape, &body)?, nodes)))
}
