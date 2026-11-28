//! Control flow: If, Loop, Scan and SequenceMap run subgraphs on the CPU interpreter.
//! A subgraph reads names it does not define from the enclosing graphs, innermost first.
use crate::{
    Error, Result,
    extended::check_attributes,
    ir::{Program, attr},
    onnx::{Node, Opset},
    tensor::{Data, Tensor, volume},
    value::Value,
};
use std::{collections::HashMap, sync::Arc};

/// The values visible to a graph while it runs: its own, then those of enclosing graphs.
pub(crate) struct Scope<'a> {
    pub values: HashMap<String, Value>,
    pub outer: Option<&'a Scope<'a>>,
}

impl Scope<'_> {
    pub fn get(&self, name: &str) -> Result<&Value> {
        match (self.values.get(name), self.outer) {
            (Some(v), _) => Ok(v),
            (None, Some(outer)) => outer.get(name),
            (None, None) => Err(Error::Invalid(format!("undefined value {name}"))),
        }
    }
}

#[derive(Clone)]
pub enum Control {
    If {
        then: Arc<Program>,
        otherwise: Arc<Program>,
    },
    Loop(Arc<Program>),
    Scan {
        body: Arc<Program>,
        scan_inputs: usize,
        input_axes: Vec<i64>,
        input_reverse: Vec<bool>,
        output_axes: Vec<i64>,
        output_reverse: Vec<bool>,
        /// Scan-8 takes sequence lengths first and a leading batch axis on every input.
        batched: bool,
    },
    SequenceMap(Arc<Program>),
}

impl std::fmt::Debug for Control {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::If { .. } => "If",
            Self::Loop(_) => "Loop",
            Self::Scan { .. } => "Scan",
            Self::SequenceMap(_) => "SequenceMap",
        })
    }
}

pub(crate) fn lower(n: &Node, version: i64, opsets: &[Opset]) -> Result<Option<Control>> {
    let graph = |name: &str| -> Result<Arc<Program>> {
        let g = attr(n, name, 5)?
            .and_then(|a| a.graph.as_ref())
            .ok_or_else(|| Error::Invalid(format!("{} needs {name}", n.op)))?;
        Ok(Arc::new(Program::load_subgraph(g, opsets)?))
    };
    let ints =
        |name: &str| -> Result<Option<Vec<i64>>> { Ok(attr(n, name, 7)?.map(|a| a.ints.clone())) };
    Ok(Some(match n.op.as_str() {
        "If" => {
            check_attributes(n, &["then_branch", "else_branch"])?;
            Control::If {
                then: graph("then_branch")?,
                otherwise: graph("else_branch")?,
            }
        }
        "Loop" => {
            check_attributes(n, &["body"])?;
            Control::Loop(graph("body")?)
        }
        "Scan" => {
            let batched = version < 9;
            let directions = if batched {
                "directions"
            } else {
                "scan_input_directions"
            };
            check_attributes(
                n,
                &[
                    "body",
                    "num_scan_inputs",
                    directions,
                    "scan_input_axes",
                    "scan_output_axes",
                    "scan_output_directions",
                ],
            )?;
            let scan_inputs = attr(n, "num_scan_inputs", 2)?
                .and_then(|a| usize::try_from(a.i).ok())
                .ok_or_else(|| Error::Invalid("Scan needs num_scan_inputs".into()))?;
            let flags = |v: Option<Vec<i64>>| v.map(|v| v.iter().map(|&d| d != 0).collect());
            if batched
                && (ints("scan_input_axes")?.is_some() || ints("scan_output_axes")?.is_some())
            {
                return Err(Error::Invalid("Scan-8 has no axes attributes".into()));
            }
            Control::Scan {
                body: graph("body")?,
                scan_inputs,
                input_axes: ints("scan_input_axes")?.unwrap_or_else(|| vec![0; scan_inputs]),
                input_reverse: flags(ints(directions)?).unwrap_or_else(|| vec![false; scan_inputs]),
                output_axes: ints("scan_output_axes")?.unwrap_or_default(),
                output_reverse: flags(ints("scan_output_directions")?).unwrap_or_default(),
                batched,
            }
        }
        "SequenceMap" => {
            check_attributes(n, &["body"])?;
            Control::SequenceMap(graph("body")?)
        }
        _ => return Ok(None),
    }))
}

impl Control {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        match self {
            Self::If { .. } => ((1, 1), (1, usize::MAX)),
            Self::Loop(_) => ((2, usize::MAX), (1, usize::MAX)),
            Self::Scan { .. } | Self::SequenceMap(_) => ((1, usize::MAX), (1, usize::MAX)),
        }
    }

    /// Run with the named inputs read from `scope`; an empty name is an omitted input.
    pub(crate) fn run(&self, scope: &Scope, inputs: &[String]) -> Result<Vec<Value>> {
        let get = |i: usize| -> Result<Option<Value>> {
            match inputs.get(i) {
                Some(name) if !name.is_empty() => scope.get(name).map(|v| Some(v.clone())),
                _ => Ok(None),
            }
        };
        match self {
            Self::If { then, otherwise } => {
                let cond = get(0)?.ok_or_else(|| Error::Invalid("If needs a condition".into()))?;
                let branch = if truth(cond.tensor()?)? {
                    then
                } else {
                    otherwise
                };
                branch.execute(vec![], Some(scope), None)
            }
            Self::Loop(body) => {
                let limit = get(0)?.map(|v| integer(v.tensor()?)).transpose()?;
                let mut cond = match get(1)? {
                    Some(v) => truth(v.tensor()?)?,
                    None => true,
                };
                let mut carried = (2..inputs.len())
                    .map(|i| get(i)?.ok_or_else(|| Error::Invalid("Loop state is missing".into())))
                    .collect::<Result<Vec<_>>>()?;
                let states = carried.len();
                let scan_count = body
                    .output_names()
                    .len()
                    .checked_sub(1 + states)
                    .ok_or_else(|| Error::Invalid("Loop body outputs".into()))?;
                let mut scans: Vec<Vec<Tensor>> = vec![Vec::new(); scan_count];
                let mut i = 0i64;
                while limit.is_none_or(|m| i < m) && cond {
                    let mut args = vec![
                        Value::Tensor(scalar_like(body, 0, Data::I64(vec![i]))),
                        Value::Tensor(scalar_like(body, 1, Data::Bool(vec![cond]))),
                    ];
                    args.extend(carried);
                    let mut out = body.execute(args, Some(scope), None)?.into_iter();
                    cond = truth(out.next().unwrap().tensor()?)?;
                    carried = out.by_ref().take(states).collect();
                    for (scan, slice) in scans.iter_mut().zip(out) {
                        scan.push(slice.into_tensor()?);
                    }
                    i += 1;
                }
                let mut results = carried;
                for scan in scans {
                    results.push(Value::Tensor(if scan.is_empty() {
                        Tensor {
                            shape: vec![0],
                            data: Data::F32(vec![]),
                        }
                    } else {
                        stack(&scan, 0)?
                    }));
                }
                Ok(results)
            }
            Self::Scan {
                body,
                scan_inputs,
                input_axes,
                input_reverse,
                output_axes,
                output_reverse,
                batched,
            } => {
                let values = (usize::from(*batched)..inputs.len())
                    .map(|i| {
                        get(i)?
                            .ok_or_else(|| Error::Invalid("Scan input is missing".into()))?
                            .into_tensor()
                    })
                    .collect::<Result<Vec<_>>>()?;
                let states = values
                    .len()
                    .checked_sub(*scan_inputs)
                    .ok_or_else(|| Error::Invalid("Scan input count".into()))?;
                let spec = ScanSpec {
                    body,
                    states,
                    input_axes,
                    input_reverse,
                    output_axes,
                    output_reverse,
                    scope,
                };
                if !*batched {
                    let out = spec.run(values, None)?;
                    return Ok(out.into_iter().map(Value::Tensor).collect());
                }
                // Scan-8: run each batch entry separately and stack the results.
                let lengths = get(0)?.map(Value::into_tensor).transpose()?;
                let batch = values
                    .first()
                    .map_or(0, |t| t.shape.first().copied().unwrap_or(0));
                let mut per_output: Vec<Vec<Tensor>> = Vec::new();
                for b in 0..batch {
                    let row = values
                        .iter()
                        .map(|t| slice(t, 0, b))
                        .collect::<Result<Vec<_>>>()?;
                    let length = match &lengths {
                        Some(t) => match t.data.cast(7)? {
                            Data::I64(v) => Some(
                                usize::try_from(v[b])
                                    .map_err(|_| Error::Invalid("Scan sequence length".into()))?,
                            ),
                            _ => unreachable!(),
                        },
                        None => None,
                    };
                    let out = spec.run(row, length)?;
                    per_output.resize(out.len(), Vec::new());
                    for (k, t) in out.into_iter().enumerate() {
                        per_output[k].push(t);
                    }
                }
                per_output
                    .iter()
                    .map(|parts| stack(parts, 0).map(Value::Tensor))
                    .collect()
            }
            Self::SequenceMap(body) => {
                let first = get(0)?.ok_or_else(|| Error::Invalid("SequenceMap input".into()))?;
                let items = first.sequence()?.to_vec();
                let extra = (1..inputs.len())
                    .map(|i| get(i)?.ok_or_else(|| Error::Invalid("SequenceMap input".into())))
                    .collect::<Result<Vec<_>>>()?;
                let mut outputs: Vec<Vec<Tensor>> = vec![Vec::new(); body.output_names().len()];
                for (j, item) in items.into_iter().enumerate() {
                    let mut args = vec![Value::Tensor(item)];
                    for v in &extra {
                        args.push(match v {
                            Value::Sequence(s) => Value::Tensor(
                                s.get(j)
                                    .ok_or_else(|| {
                                        Error::Invalid("SequenceMap lengths differ".into())
                                    })?
                                    .clone(),
                            ),
                            other => other.clone(),
                        });
                    }
                    let out = body.execute(args, Some(scope), None)?;
                    for (k, v) in out.into_iter().enumerate() {
                        outputs[k].push(v.into_tensor()?);
                    }
                }
                Ok(outputs.into_iter().map(Value::Sequence).collect())
            }
        }
    }
}

/// The parameters of one unbatched Scan.
struct ScanSpec<'a> {
    body: &'a Program,
    states: usize,
    input_axes: &'a [i64],
    input_reverse: &'a [bool],
    output_axes: &'a [i64],
    output_reverse: &'a [bool],
    scope: &'a Scope<'a>,
}

impl ScanSpec<'_> {
    /// Iterate over the scan inputs, optionally over only their first `length` slices.
    fn run(&self, mut values: Vec<Tensor>, length: Option<usize>) -> Result<Vec<Tensor>> {
        let scanned = values.split_off(self.states);
        let mut states = values;
        let axes = scanned
            .iter()
            .enumerate()
            .map(|(j, t)| {
                crate::reduce::axis(self.input_axes.get(j).copied().unwrap_or(0), t.shape.len())
            })
            .collect::<Result<Vec<_>>>()?;
        let steps = scanned.first().map_or(0, |t| t.shape[axes[0]]);
        if scanned.iter().zip(&axes).any(|(t, &d)| t.shape[d] != steps) {
            return Err(Error::Invalid("Scan inputs differ in length".into()));
        }
        let steps = length.map_or(steps, |n| n.min(steps));
        let mut outputs: Vec<Vec<Tensor>> = Vec::new();
        for step in 0..steps {
            let mut args: Vec<Value> = states.drain(..).map(Value::Tensor).collect();
            for (j, t) in scanned.iter().enumerate() {
                let reverse = self.input_reverse.get(j).copied().unwrap_or(false);
                let at = if reverse { steps - 1 - step } else { step };
                args.push(Value::Tensor(slice(t, axes[j], at)?));
            }
            let mut out = self.body.execute(args, Some(self.scope), None)?.into_iter();
            states = out
                .by_ref()
                .take(self.states)
                .map(Value::into_tensor)
                .collect::<Result<_>>()?;
            let slices = out.map(Value::into_tensor).collect::<Result<Vec<_>>>()?;
            outputs.resize(slices.len(), Vec::new());
            for (k, t) in slices.into_iter().enumerate() {
                outputs[k].push(t);
            }
        }
        let mut results = states;
        for (k, mut parts) in outputs.into_iter().enumerate() {
            if self.output_reverse.get(k).copied().unwrap_or(false) {
                parts.reverse();
            }
            let rank = parts[0].shape.len() + 1;
            let axis = crate::reduce::axis(self.output_axes.get(k).copied().unwrap_or(0), rank)?;
            results.push(stack(&parts, axis)?);
        }
        Ok(results)
    }
}

/// Element `at` along axis `d`, with that axis removed.
fn slice(t: &Tensor, d: usize, at: usize) -> Result<Tensor> {
    let len = *t
        .shape
        .get(d)
        .ok_or_else(|| Error::Invalid("slice axis".into()))?;
    let inner = volume(&t.shape[d + 1..])?;
    let outer = volume(&t.shape[..d])?;
    let indices = (0..outer).flat_map(|o| (0..inner).map(move |k| (o * len + at) * inner + k));
    let mut shape = t.shape.clone();
    shape.remove(d);
    Ok(Tensor {
        shape,
        data: t.data.select(indices),
    })
}

// The boolean value of a scalar or one-element condition.
fn truth(t: &Tensor) -> Result<bool> {
    match &t.data {
        Data::Bool(v) if v.len() == 1 => Ok(v[0]),
        _ => Err(Error::Invalid("condition must be one boolean".into())),
    }
}

fn integer(t: &Tensor) -> Result<i64> {
    match &t.data {
        Data::I64(v) if v.len() == 1 => Ok(v[0]),
        _ => Err(Error::Invalid("trip count must be one int64".into())),
    }
}

/// A one-element tensor shaped as the body declares its input: rank 0 or rank 1.
fn scalar_like(body: &Program, input: usize, data: Data) -> Tensor {
    let rank1 = body.declared_rank(input).is_some_and(|rank| rank == 1);
    Tensor {
        shape: if rank1 { vec![1] } else { vec![] },
        data,
    }
}

//// Stack equally shaped tensors along a new axis.
pub(crate) fn stack(parts: &[Tensor], axis: usize) -> Result<Tensor> {
    let expanded = parts
        .iter()
        .map(|p| {
            let mut shape = p.shape.clone();
            if axis > shape.len() {
                return Err(Error::Invalid("stack axis".into()));
            }
            shape.insert(axis, 1);
            Ok(Tensor {
                shape,
                data: p.data.clone(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    crate::shape::concat(&expanded.iter().collect::<Vec<_>>(), axis as i64)
}
