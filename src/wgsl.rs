use crate::{
    Error, Result,
    gpu::{Gpu, Value},
    ir::{Binary, Op, Unary},
    tensor::{broadcast, broadcast_strides, volume},
};

fn index(input: &[usize], output: &[usize], var: &str) -> Result<String> {
    let strides = broadcast_strides(input, output)?;
    let mut terms = vec!["0u".to_string()];
    let mut step = 1;
    for (&d, &s) in output.iter().zip(&strides).rev() {
        if s != 0 && d != 0 {
            terms.push(format!("(({var})/{}u%{d}u)*{s}u", step.max(1)));
        }
        step *= d;
    }
    Ok(terms.join("+"))
}

fn unary(op: Unary, alpha: f32, beta: f32) -> String {
    let a = format!("bitcast<f32>({}u)", alpha.to_bits());
    let b = format!("bitcast<f32>({}u)", beta.to_bits());
    match op {
        Unary::Neg => "-x".into(),
        Unary::Reciprocal => "1.0/x".into(),
        Unary::Relu => "max(x,0.0)".into(),
        Unary::Sigmoid => "1.0/(1.0+exp(-x))".into(),
        Unary::Softplus => "max(x,0.0)+select(log(1.0+exp(-abs(x))), exp(-abs(x))*(1.0-0.5*exp(-abs(x))), abs(x)>5.0)".into(),
        Unary::Softsign => "x/(1.0+abs(x))".into(),
        Unary::Elu => format!("select(x,{a}*(exp(x)-1.0),x<0.0)"),
        Unary::LeakyRelu => format!("select(x,{a}*x,x<0.0)"),
        Unary::HardSigmoid => format!("clamp({a}*x+{b},0.0,1.0)"),
        Unary::ThresholdedRelu => format!("select(0.0,x,x>{a})"),
        Unary::HardSwish => "x*clamp(x/6.0+0.5,0.0,1.0)".into(),
        Unary::Selu => format!("{b}*select(x,{a}*(exp(x)-1.0),x<0.0)"),
        f => format!("{}(x)", format!("{f:?}").to_lowercase()),
    }
}

pub(crate) fn execute(gpu: &Gpu, op: &Op, args: &[&Value]) -> Result<Value> {
    let a = args[0];
    let (shape, body) = match op {
        Op::Unary(f, alpha, beta) => (
            a.shape.clone(),
            format!("let x=a0[i]; dst[i]={};", unary(*f, *alpha, *beta)),
        ),
        Op::Binary(f) => {
            let shape = broadcast(&a.shape, &args[1].shape)?;
            let x = index(&a.shape, &shape, "i")?;
            let y = index(&args[1].shape, &shape, "i")?;
            let expr = match f {
                Binary::Add => "x+y",
                Binary::Mul => "x*y",
                Binary::Sub => "x-y",
                Binary::Div => "x/y",
                Binary::Mod { fmod: true } => "x%y",
                Binary::Mod { fmod: false } => {
                    return Err(Error::Unsupported("GPU integer Mod".into()));
                }
                Binary::PRelu => "select(x,x*y,x<0.0)",
                Binary::Max => "max(x,y)",
                Binary::Min => "min(x,y)",
                Binary::Pow => {
                    "select(select(pow(abs(x),y),-pow(abs(x),y),x<0.0 && abs(y)%2.0==1.0),bitcast<f32>(0x7fc00000u),x<0.0 && y!=trunc(y))"
                }
            };
            (
                shape,
                format!("let x=a0[{x}]; let y=a1[{y}]; dst[i]={expr};"),
            )
        }
        Op::Gemm {
            trans_a,
            trans_b,
            alpha,
            beta,
        } => {
            let ([ar, ac], [br, bc]) = (a.shape.as_slice(), args[1].shape.as_slice()) else {
                return Err(Error::Invalid("Gemm rank".into()));
            };
            let (m, k, sa) = if *trans_a {
                (*ac, *ar, format!("j*{ac}u+row"))
            } else {
                (*ar, *ac, format!("row*{ac}u+j"))
            };
            let (n, kb, sb) = if *trans_b {
                (*br, *bc, format!("col*{bc}u+j"))
            } else {
                (*bc, *br, format!("j*{bc}u+col"))
            };
            if k != kb {
                return Err(Error::Invalid("Gemm contraction".into()));
            }
            let bias = if args.len() == 3 {
                format!(
                    "+bitcast<f32>({}u)*a2[{}]",
                    beta.to_bits(),
                    index(&args[2].shape, &[m, n], "i")?
                )
            } else {
                String::new()
            };
            (
                vec![m, n],
                format!(
                    "let row=i/{cols}u; let col=i%{cols}u; var sum=0.0; for(var j=0u;j<{k}u;j++){{sum+=a0[{sa}]*a1[{sb}];}} dst[i]=bitcast<f32>({}u)*sum{bias};",
                    alpha.to_bits(),
                    cols = n.max(1)
                ),
            )
        }
        Op::MatMul => {
            let b = args[1];
            let (m, k, ab) = match a.shape.as_slice() {
                [p @ .., m, k] => (*m, *k, p),
                [k] => (1, *k, &[][..]),
                _ => return Err(Error::Invalid("MatMul rank".into())),
            };
            let (kb, n, bb) = match b.shape.as_slice() {
                [p @ .., k, n] => (*k, *n, p),
                [k] => (*k, 1, &[][..]),
                _ => return Err(Error::Invalid("MatMul rank".into())),
            };
            if k != kb {
                return Err(Error::Invalid("MatMul contraction".into()));
            }
            let mut shape = broadcast(ab, bb)?;
            let ai = index(ab, &shape, "batch")?;
            let bi = index(bb, &shape, "batch")?;
            if a.shape.len() > 1 {
                shape.push(m);
            }
            if b.shape.len() > 1 {
                shape.push(n);
            }
            let cols = n.max(1);
            let rows = m.max(1);
            (
                shape,
                format!(
                    "let batch=i/{cols}u/{rows}u; let row=i/{cols}u%{rows}u; let col=i%{cols}u;
                let l=(({ai})*{m}u+row)*{k}u; let r=({bi})*{k}u*{n}u+col; var sum=0.0;
                for(var j=0u;j<{k}u;j++){{ sum+=a0[l+j]*a1[r+j*{n}u]; }} dst[i]=sum;"
                ),
            )
        }
        Op::BatchNorm {
            train: false,
            epsilon,
            ..
        } => {
            let [_, c, spatial @ ..] = a.shape.as_slice() else {
                return Err(Error::Invalid("BatchNorm rank".into()));
            };
            if args[1..].iter().any(|v| v.shape != [*c]) {
                return Err(Error::Invalid("BatchNorm parameter shape".into()));
            }
            (
                a.shape.clone(),
                format!(
                    "let j=i/{}u%{}u; dst[i]=(a0[i]-a3[j])*inverseSqrt(a4[j]+bitcast<f32>({}u))*a1[j]+a2[j];",
                    volume(spatial)?.max(1),
                    c.max(&1),
                    epsilon.to_bits()
                ),
            )
        }
        Op::Conv(spec) => return spatial(gpu, args, spec, None),
        Op::Pool {
            window,
            max,
            global,
            ceil,
            include_pad,
            ..
        } => {
            return spatial(
                gpu,
                args,
                window,
                Some((*max, *global, *ceil, *include_pad)),
            );
        }
        _ => return Err(Error::Unsupported(format!("GPU {op:?}"))),
    };
    gpu.dispatch(args, shape, &body)
}

fn spatial(
    gpu: &Gpu,
    args: &[&Value],
    spec: &crate::conv::Conv,
    pool: Option<(bool, bool, bool, bool)>,
) -> Result<Value> {
    let [batch, channels, input @ ..] = args[0].shape.as_slice() else {
        return Err(Error::Invalid("spatial input rank".into()));
    };
    let (max, global, ceil, pad) = pool.unwrap_or_default();
    let (filters, per, kernel) = if pool.is_some() {
        (
            *channels,
            1,
            if global {
                input
            } else {
                spec.kernel
                    .as_deref()
                    .ok_or_else(|| Error::Invalid("pool kernel".into()))?
            },
        )
    } else {
        let [f, c, k @ ..] = args[1].shape.as_slice() else {
            return Err(Error::Invalid("Conv weight rank".into()));
        };
        if spec.groups == 0
            || c.checked_mul(spec.groups) != Some(*channels)
            || f % spec.groups != 0
            || spec.kernel.as_deref().is_some_and(|decl| decl != k)
            || args.get(2).is_some_and(|b| b.shape != [*f])
        {
            return Err(Error::Invalid("Conv group, kernel or bias shape".into()));
        }
        (*f, *c, k)
    };
    let w = spec.window(input, kernel, ceil)?;
    let shape = [[*batch, filters].as_slice(), &w.shape].concat();
    let mut coords = String::from("var at=0u; var inside=true; var padded=true;");
    for d in 0..input.len() {
        let out_step = volume(&w.shape[d + 1..])?.max(1);
        let tap_step = volume(&kernel[d + 1..])?;
        let right = spec.pads.as_ref().map_or(0, |p| p[input.len() + d]);
        let padded_check = if ceil
            && matches!(
                spec.padding,
                crate::conv::Padding::Explicit | crate::conv::Padding::Valid
            ) {
            format!("padded=padded && p{d}<{}i;", input[d] + right)
        } else {
            String::new()
        };
        if w.starts[d] > i32::MAX as u128 || input[d].saturating_add(right) > i32::MAX as usize {
            return Err(Error::Unsupported("GPU window coordinate range".into()));
        }
        coords += &format!(
            "let p{d}=i32(pos/{out_step}u%{}u*{}u+tap/{tap_step}u%{}u*{}u)-{}i;
            inside=inside && p{d}>=0 && p{d}<{}i; at=at*{}u+u32(p{d}); {padded_check}",
            w.shape[d].max(1),
            w.strides[d],
            kernel[d],
            w.dilations[d],
            w.starts[d],
            input[d],
            input[d]
        );
    }
    let plane = volume(input)?;
    let out = volume(&w.shape)?.max(1);
    let taps = volume(kernel)?;
    let f = filters.max(1);
    let mut body =
        format!("let pos=i%{out}u; let f=i/{out}u%{f}u; let batch=i/{out}u/{f}u; var count=0u;");
    if pool.is_some() {
        body += if max {
            "var acc=bitcast<f32>(0xff800000u);"
        } else {
            "var acc=0.0;"
        };
        let update = if max { "acc=max(acc,x);" } else { "acc+=x;" };
        body += &format!(
            "for(var tap=0u;tap<{taps}u;tap++){{{coords} if inside {{let x=a0[(batch*{f}u+f)*{plane}u+at]; {update} }} if {} {{count++;}} }}",
            if pad { "padded" } else { "inside" }
        );
        body += if max {
            "dst[i]=acc;"
        } else {
            "dst[i]=acc/f32(count);"
        };
    } else {
        let init = if args.len() == 3 { "a2[f]" } else { "0.0" };
        body+=&format!("var acc={init}; let g=f/{}u; for(var tap=0u;tap<{taps}u;tap++){{{coords}
            if inside {{for(var c=0u;c<{per}u;c++){{acc+=a0[(batch*{channels}u+g*{per}u+c)*{plane}u+at]*a1[(f*{per}u+c)*{taps}u+tap];}}}} }} dst[i]=acc;",(filters/spec.groups).max(1));
    }
    gpu.dispatch(args, shape, &body)
}
