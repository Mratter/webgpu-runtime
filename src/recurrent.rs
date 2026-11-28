//! The recurrent layers RNN, GRU and LSTM, in every direction and layout, with sequence
//! lengths, initial states, peepholes, clipping and custom activations. Arithmetic is
//! f64; results take the input type.
use crate::{
    Error, Result,
    extended::{check_attributes, optional, required},
    ir::attr,
    onnx::Node,
    tensor::{Data, Tensor},
};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Cell {
    Rnn,
    Gru { linear_before_reset: bool },
    Lstm { input_forget: bool },
}

impl Cell {
    fn gates(self) -> usize {
        match self {
            Self::Rnn => 1,
            Self::Gru { .. } => 3,
            Self::Lstm { .. } => 4,
        }
    }
    fn default_activations(self) -> &'static [&'static str] {
        match self {
            Self::Rnn => &["Tanh"],
            Self::Gru { .. } => &["Sigmoid", "Tanh"],
            Self::Lstm { .. } => &["Sigmoid", "Tanh", "Tanh"],
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Activation {
    Relu,
    Tanh,
    Sigmoid,
    Affine(f64, f64),
    LeakyRelu(f64),
    ThresholdedRelu(f64),
    ScaledTanh(f64, f64),
    HardSigmoid(f64, f64),
    Elu(f64),
    Softsign,
    Softplus,
}

impl Activation {
    fn apply(self, x: f64) -> f64 {
        match self {
            Self::Relu => x.max(0.),
            Self::Tanh => x.tanh(),
            Self::Sigmoid => 1. / (1. + (-x).exp()),
            Self::Affine(a, b) => a * x + b,
            Self::LeakyRelu(a) => {
                if x < 0. {
                    a * x
                } else {
                    x
                }
            }
            Self::ThresholdedRelu(a) => {
                if x > a {
                    x
                } else {
                    0.
                }
            }
            Self::ScaledTanh(a, b) => a * (b * x).tanh(),
            Self::HardSigmoid(a, b) => (a * x + b).clamp(0., 1.),
            Self::Elu(a) => {
                if x < 0. {
                    a * (x.exp() - 1.)
                } else {
                    x
                }
            }
            Self::Softsign => x / (1. + x.abs()),
            Self::Softplus => (1. + x.exp()).ln(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Recurrent {
    cell: Cell,
    hidden: usize,
    directions: Vec<bool>,
    /// The activations of each direction, in the order the cell applies them.
    activations: Vec<Vec<Activation>>,
    clip: Option<f64>,
    batch_first: bool,
}

pub(crate) fn lower(n: &Node, _version: i64) -> Result<Option<Recurrent>> {
    let cell = match n.op.as_str() {
        "RNN" => Cell::Rnn,
        "GRU" => Cell::Gru {
            linear_before_reset: attr(n, "linear_before_reset", 2)?.is_some_and(|a| a.i != 0),
        },
        "LSTM" => Cell::Lstm {
            input_forget: attr(n, "input_forget", 2)?.is_some_and(|a| a.i != 0),
        },
        _ => return Ok(None),
    };
    check_attributes(
        n,
        &[
            "activation_alpha",
            "activation_beta",
            "activations",
            "clip",
            "direction",
            "hidden_size",
            "layout",
            "linear_before_reset",
            "input_forget",
        ],
    )?;
    let hidden = attr(n, "hidden_size", 2)?
        .and_then(|a| usize::try_from(a.i).ok())
        .filter(|&h| h > 0)
        .ok_or_else(|| Error::Invalid(format!("{} needs hidden_size", n.op)))?;
    let directions = match attr(n, "direction", 3)?.map_or(&b"forward"[..], |a| &a.s) {
        b"forward" => vec![false],
        b"reverse" => vec![true],
        b"bidirectional" => vec![false, true],
        _ => return Err(Error::Invalid("recurrent direction".into())),
    };
    let names: Vec<String> = match attr(n, "activations", 8)? {
        Some(a) => a
            .strings
            .iter()
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect(),
        None => directions
            .iter()
            .flat_map(|_| cell.default_activations().iter().map(|s| s.to_string()))
            .collect(),
    };
    let per = cell.default_activations().len();
    if names.len() != per * directions.len() {
        return Err(Error::Invalid("recurrent activation count".into()));
    }
    // Activations that take parameters consume the alpha and beta lists in order.
    let alphas = attr(n, "activation_alpha", 6)?.map_or(vec![], |a| a.floats.clone());
    let betas = attr(n, "activation_beta", 6)?.map_or(vec![], |a| a.floats.clone());
    let (mut ai, mut bi) = (0, 0);
    let mut next = |list: &[f32], i: &mut usize, default: f64| {
        let v = list.get(*i).map_or(default, |&x| f64::from(x));
        *i += 1;
        v
    };
    let mut parsed = Vec::new();
    for name in &names {
        parsed.push(match name.to_ascii_lowercase().as_str() {
            "relu" => Activation::Relu,
            "tanh" => Activation::Tanh,
            "sigmoid" => Activation::Sigmoid,
            "affine" => Activation::Affine(next(&alphas, &mut ai, 1.), next(&betas, &mut bi, 0.)),
            "leakyrelu" => Activation::LeakyRelu(next(&alphas, &mut ai, 0.01)),
            "thresholdedrelu" => Activation::ThresholdedRelu(next(&alphas, &mut ai, 1.)),
            "scaledtanh" => {
                Activation::ScaledTanh(next(&alphas, &mut ai, 1.), next(&betas, &mut bi, 1.))
            }
            "hardsigmoid" => {
                Activation::HardSigmoid(next(&alphas, &mut ai, 0.2), next(&betas, &mut bi, 0.5))
            }
            "elu" => Activation::Elu(next(&alphas, &mut ai, 1.)),
            "softsign" => Activation::Softsign,
            "softplus" => Activation::Softplus,
            other => return Err(Error::Unsupported(format!("recurrent activation {other}"))),
        });
    }
    Ok(Some(Recurrent {
        cell,
        hidden,
        activations: parsed.chunks(per).map(<[_]>::to_vec).collect(),
        directions,
        clip: attr(n, "clip", 1)?.map(|a| f64::from(a.f)),
        batch_first: attr(n, "layout", 2)?.is_some_and(|a| a.i != 0),
    }))
}

fn doubles(t: &Tensor) -> Result<Vec<f64>> {
    match t.data.cast(11)? {
        Data::F64(v) => Ok(v),
        _ => unreachable!(),
    }
}

impl Recurrent {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        let inputs = if matches!(self.cell, Cell::Lstm { .. }) {
            8
        } else {
            6
        };
        let outputs = if matches!(self.cell, Cell::Lstm { .. }) {
            3
        } else {
            2
        };
        ((3, inputs), (1, outputs))
    }

    pub(crate) fn evaluate(&self, args: &[Option<&Tensor>], outputs: usize) -> Result<Vec<Tensor>> {
        let op = format!("{:?}", self.cell);
        let x = required(args, 0, &op)?;
        let (w, r) = (required(args, 1, &op)?, required(args, 2, &op)?);
        let dtype = x.data.dtype();
        let [a, b, input] = x.shape[..] else {
            return Err(Error::Invalid("recurrent input rank".into()));
        };
        let (steps, batch) = if self.batch_first { (b, a) } else { (a, b) };
        let (h, g, dirs) = (self.hidden, self.cell.gates(), self.directions.len());
        if w.shape != [dirs, g * h, input] || r.shape != [dirs, g * h, h] {
            return Err(Error::Invalid("recurrent weight shape".into()));
        }
        let xs = doubles(x)?;
        let (ws, rs) = (doubles(w)?, doubles(r)?);
        let bias = optional(args, 3).map(doubles).transpose()?;
        let lengths = match optional(args, 4) {
            Some(t) => match t.data.cast(7)? {
                Data::I64(v) if t.shape.len() == 1 => v
                    .iter()
                    .map(|&n| {
                        usize::try_from(n).map_err(|_| Error::Invalid("sequence length".into()))
                    })
                    .collect::<Result<Vec<_>>>()?,
                _ => return Err(Error::Invalid("sequence lengths must be a vector".into())),
            },
            None => vec![steps; batch],
        };
        if lengths.len() != batch || lengths.iter().any(|&n| n > steps) {
            return Err(Error::Invalid("recurrent sequence lengths".into()));
        }
        let initial_h = optional(args, 5).map(doubles).transpose()?;
        let initial_c = optional(args, 6).map(doubles).transpose()?;
        let peepholes = optional(args, 7).map(doubles).transpose()?;
        let input_at = |t: usize, b: usize, k: usize| {
            if self.batch_first {
                xs[(b * steps + t) * input + k]
            } else {
                xs[(t * batch + b) * input + k]
            }
        };
        // Y is (steps, directions, batch, hidden); padded steps stay zero.
        let mut y = vec![0.; steps * dirs * batch * h];
        let mut final_h = vec![0.; dirs * batch * h];
        let mut final_c = vec![0.; dirs * batch * h];
        for (d, &reverse) in self.directions.iter().enumerate() {
            let act = &self.activations[d];
            let weight = |row: usize, k: usize| ws[(d * g * h + row) * input + k];
            let recur = |row: usize, k: usize| rs[(d * g * h + row) * h + k];
            let bias_w = |row: usize| bias.as_ref().map_or(0., |v| v[d * 2 * g * h + row]);
            let bias_r = |row: usize| bias.as_ref().map_or(0., |v| v[d * 2 * g * h + g * h + row]);
            let peep = |gate: usize, j: usize| {
                peepholes
                    .as_ref()
                    .map_or(0., |p| p[d * 3 * h + gate * h + j])
            };
            for bi in 0..batch {
                // Initial states follow the layout: (directions, batch) or the reverse.
                let at = if self.batch_first {
                    (bi * dirs + d) * h
                } else {
                    (d * batch + bi) * h
                };
                let start = |v: &Option<Vec<f64>>| {
                    v.as_ref().map_or(vec![0.; h], |v| v[at..at + h].to_vec())
                };
                let mut state = start(&initial_h);
                let mut cell = start(&initial_c);
                let n = lengths[bi];
                for step in 0..n {
                    let t = if reverse { n - 1 - step } else { step };
                    // Input and recurrent projections of every gate row, plus biases.
                    let project = |row: usize, previous: &[f64]| {
                        let xw: f64 = (0..input)
                            .map(|k| input_at(t, bi, k) * weight(row, k))
                            .sum();
                        let hr: f64 = (0..h).map(|k| previous[k] * recur(row, k)).sum();
                        (xw + bias_w(row), hr + bias_r(row))
                    };
                    let clip = |v: f64| self.clip.map_or(v, |c| v.clamp(-c, c));
                    let next = match self.cell {
                        Cell::Rnn => (0..h)
                            .map(|j| {
                                let (xw, hr) = project(j, &state);
                                act[0].apply(clip(xw + hr))
                            })
                            .collect::<Vec<_>>(),
                        Cell::Gru {
                            linear_before_reset,
                        } => {
                            // Gate rows are ordered update (z), reset (r), hidden (h).
                            let z: Vec<f64> = (0..h)
                                .map(|j| {
                                    let (xw, hr) = project(j, &state);
                                    act[0].apply(clip(xw + hr))
                                })
                                .collect();
                            let reset: Vec<f64> = (0..h)
                                .map(|j| {
                                    let (xw, hr) = project(h + j, &state);
                                    act[0].apply(clip(xw + hr))
                                })
                                .collect();
                            let gated: Vec<f64> = (0..h).map(|k| reset[k] * state[k]).collect();
                            (0..h)
                                .map(|j| {
                                    let row = 2 * h + j;
                                    let candidate = if linear_before_reset {
                                        let (xw, hr) = project(row, &state);
                                        xw + reset[j] * hr
                                    } else {
                                        let (xw, hr) = project(row, &gated);
                                        xw + hr
                                    };
                                    let c = act[1].apply(clip(candidate));
                                    (1. - z[j]) * c + z[j] * state[j]
                                })
                                .collect()
                        }
                        Cell::Lstm { input_forget } => {
                            // Gate rows are ordered input, output, forget, cell.
                            let gate = |k: usize, j: usize| {
                                let (xw, hr) = project(k * h + j, &state);
                                xw + hr
                            };
                            let mut next_cell = vec![0.; h];
                            let mut out = vec![0.; h];
                            for j in 0..h {
                                let i = act[0].apply(clip(gate(0, j) + peep(0, j) * cell[j]));
                                let f = if input_forget {
                                    1. - i
                                } else {
                                    act[0].apply(clip(gate(2, j) + peep(2, j) * cell[j]))
                                };
                                let c = act[1].apply(clip(gate(3, j)));
                                next_cell[j] = f * cell[j] + i * c;
                                let o = act[0].apply(clip(gate(1, j) + peep(1, j) * next_cell[j]));
                                out[j] = o * act[2].apply(next_cell[j]);
                            }
                            cell = next_cell;
                            out
                        }
                    };
                    state = next;
                    y[((t * dirs + d) * batch + bi) * h..][..h].copy_from_slice(&state);
                }
                final_h[(d * batch + bi) * h..][..h].copy_from_slice(&state);
                final_c[(d * batch + bi) * h..][..h].copy_from_slice(&cell);
            }
        }
        let tensor = |shape: Vec<usize>, values: Vec<f64>| -> Result<Tensor> {
            Ok(Tensor {
                shape,
                data: Data::F64(values).cast(i64::from(dtype))?,
            })
        };
        let (y_shape, y) = if self.batch_first {
            // (batch, steps, directions, hidden)
            let mut v = vec![0.; y.len()];
            for t in 0..steps {
                for d in 0..dirs {
                    for bi in 0..batch {
                        let from = ((t * dirs + d) * batch + bi) * h;
                        let to = ((bi * steps + t) * dirs + d) * h;
                        v[to..to + h].copy_from_slice(&y[from..from + h]);
                    }
                }
            }
            (vec![batch, steps, dirs, h], v)
        } else {
            (vec![steps, dirs, batch, h], y)
        };
        let state_shape = |v: Vec<f64>| -> Result<Tensor> {
            if self.batch_first {
                let mut out = vec![0.; v.len()];
                for d in 0..dirs {
                    for bi in 0..batch {
                        out[(bi * dirs + d) * h..][..h]
                            .copy_from_slice(&v[(d * batch + bi) * h..][..h]);
                    }
                }
                tensor(vec![batch, dirs, h], out)
            } else {
                tensor(vec![dirs, batch, h], v)
            }
        };
        let mut results = vec![tensor(y_shape, y)?, state_shape(final_h)?];
        if outputs > 2 {
            results.push(state_shape(final_c)?);
        }
        Ok(results)
    }
}
