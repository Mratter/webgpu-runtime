use crate::{
    Error, Result,
    gpu::{Gpu, Value},
    ir::{Binary, Op, Unary},
    tensor::{broadcast, broadcast_strides, volume},
};

fn index(input: &[usize], output: &[usize], var: &str) -> Result<String> {
    coordinate(output, &broadcast_strides(input, output)?, var)
}

fn coordinate(output: &[usize], strides: &[usize], var: &str) -> Result<String> {
    let mut terms = vec!["0u".to_string()];
    let mut step = 1;
    for (&d, &s) in output.iter().zip(strides).rev() {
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

pub(crate) fn execute(
    gpu: &Gpu,
    op: &Op,
    args: &[&Value],
    tail: Option<(Unary, f32, f32)>,
) -> Result<Value> {
    let a = args[0];
    if matches!(op, Op::Unary(Unary::Erf, ..)) {
        // Abramowitz and Stegun 7.1.26.
        return gpu.dispatch(
            args,
            a.shape.clone(),
            "let x=a0[i]; let t=1.0/(1.0+0.3275911*abs(x));
        let poly=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;
        dst[i]=sign(x)*(1.0-poly*exp(-x*x));",
        );
    }
    let (shape, mut body) = match op {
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
        Op::Gather {
            axis,
            elements: false,
        } if args[1].integers.is_some() && a.integers.is_none() => {
            let d = crate::reduce::axis(*axis, a.shape.len())?;
            let ids = args[1].integers.as_ref().unwrap();
            let ids = ids
                .iter()
                .map(|&j| {
                    crate::reduce::axis(j, a.shape[d]).and_then(|x| {
                        u32::try_from(x)
                            .map(f32::from_bits)
                            .map_err(|_| Error::Unsupported("GPU index range".into()))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let count = ids.len().max(1);
            let buf = gpu.upload(&crate::tensor::Tensor {
                shape: vec![ids.len()],
                data: crate::tensor::Data::F32(ids),
            })?;
            let inner = volume(&a.shape[d + 1..])?.max(1);
            let shape = [&a.shape[..d], &args[1].shape, &a.shape[d + 1..]].concat();
            return gpu.dispatch(&[a,&buf],shape,&format!("let j=i/{inner}u;let idx=bitcast<u32>(a1[j%{count}u]);dst[i]=a0[(j/{count}u*{}u+idx)*{inner}u+i%{inner}u];",a.shape[d]));
        }
        Op::Cast(1) if a.integers.is_some() => {
            let bits = a
                .integers
                .as_ref()
                .unwrap()
                .iter()
                .map(|&x| {
                    i32::try_from(x)
                        .map(|v| f32::from_bits(v as u32))
                        .map_err(|_| Error::Unsupported("GPU int64 cast outside int32".into()))
                })
                .collect::<Result<Vec<_>>>()?;
            let buf = gpu.upload(&crate::tensor::Tensor {
                shape: a.shape.clone(),
                data: crate::tensor::Data::F32(bits),
            })?;
            return gpu.dispatch(&[&buf], a.shape.clone(), "dst[i]=f32(bitcast<i32>(a0[i]));");
        }
        Op::Concat(axis) => {
            if args.len() > 7 {
                return Err(Error::Unsupported("GPU Concat binding count".into()));
            }
            let d = crate::reduce::axis(*axis, a.shape.len())?;
            let mut shape = a.shape.clone();
            shape[d] = 0;
            let inner = volume(&shape[d + 1..])?;
            let mut select = String::new();
            for (j, x) in args.iter().enumerate() {
                if x.shape.len() != shape.len()
                    || x.shape[..d] != shape[..d]
                    || x.shape[d + 1..] != shape[d + 1..]
                {
                    return Err(Error::Invalid("Concat shape".into()));
                }
                let start = shape[d] * inner;
                shape[d] += x.shape[d];
                let end = shape[d] * inner;
                let width = end - start;
                select += &format!(
                    "if pos>={start}u && pos<{end}u {{dst[i]=a{j}[row*{width}u+pos-{start}u];}}"
                );
            }
            let stride = (shape[d] * inner).max(1);
            (
                shape,
                format!("let row=i/{stride}u;let pos=i%{stride}u;{select}"),
            )
        }
        Op::ResizeNearest => {
            let shape = crate::shape::resize_shape(&a.shape, args[1].int_vector()?)?;
            let mut idx = "0u".to_string();
            for (d, &n) in shape.iter().enumerate() {
                let extent = a.shape[d];
                let step = volume(&shape[d + 1..])?.max(1);
                if (n as u128) * (extent as u128) > u32::MAX as u128 {
                    return Err(Error::Unsupported("GPU Resize coordinate range".into()));
                }
                idx = format!(
                    "(({idx})*{extent}u+(i/{step}u%{m}u)*{extent}u/{m}u)",
                    m = n.max(1)
                );
            }
            return gpu.dispatch(&args[..1], shape, &format!("dst[i]=a0[{idx}];"));
        }
        Op::InstanceNorm(eps) => {
            let [_, channels, s @ ..] = a.shape.as_slice() else {
                return Err(Error::Invalid("InstanceNorm rank".into()));
            };
            if s.is_empty() || args[1].shape != [*channels] || args[2].shape != [*channels] {
                return Err(Error::Invalid("InstanceNorm shape".into()));
            }
            let w = volume(s)?.max(1);
            let rows = volume(&a.shape)? / w;
            let stats=gpu.dispatch(&args[..1],vec![rows,2],&format!("let base=i/2u*{w}u;var m=0.0;for(var k=0u;k<{w}u;k++){{m+=a0[base+k];}}m/=f32({w}u);
                if i%2u==0u {{dst[i]=m;}}else{{var v=0.0;for(var k=0u;k<{w}u;k++){{let z=a0[base+k]-m;v+=z*z;}}dst[i]=inverseSqrt(v/f32({w}u)+bitcast<f32>({}u));}}",eps.to_bits()))?;
            return gpu.dispatch(&[a,args[1],args[2],&stats],a.shape.clone(),&format!("let row=i/{w}u;let c=row%{}u;dst[i]=(a0[i]-a3[row*2u])*a3[row*2u+1u]*a1[c]+a2[c];",channels.max(&1)));
        }
        Op::Slice {
            has_axes,
            has_steps,
        } => {
            let starts = args[1].int_vector()?;
            let ends = args[2].int_vector()?;
            let axes = if *has_axes {
                args[3].int_vector()?.to_vec()
            } else {
                (0..starts.len() as i64).collect()
            };
            let steps = if *has_steps {
                args[3 + usize::from(*has_axes)].int_vector()?.to_vec()
            } else {
                vec![1; starts.len()]
            };
            let (shape, first, step) = crate::slice::layout(&a.shape, starts, ends, &axes, &steps)?;
            let mut terms = vec!["0u".to_string()];
            for d in 0..shape.len() {
                let k = if shape[d] <= 1 { 0 } else { step[d] };
                let start = i32::try_from(first[d])
                    .map_err(|_| Error::Unsupported("GPU slice offset".into()))?;
                let k =
                    i32::try_from(k).map_err(|_| Error::Unsupported("GPU slice step".into()))?;
                terms.push(format!(
                    "u32({start}i+i32(i/{}u%{}u)*({k}i))*{}u",
                    volume(&shape[d + 1..])?.max(1),
                    shape[d].max(1),
                    volume(&a.shape[d + 1..])?
                ));
            }
            return gpu.dispatch(
                &args[..1],
                shape,
                &format!("dst[i]=a0[{}];", terms.join("+")),
            );
        }
        Op::Transpose { perm } => {
            let (shape, strides) = crate::shape::transpose_layout(&a.shape, perm.as_deref())?;
            let offset = coordinate(&shape, &strides, "i")?;
            (shape, format!("dst[i]=a0[{offset}];"))
        }
        Op::Reduce {
            kind,
            axes,
            keep,
            noop,
            ..
        } => {
            use crate::reduce::Reduction::*;
            let axes = if let Some(v) = args.get(1) {
                v.int_vector()?
            } else {
                axes
            };
            let mut mask = vec![axes.is_empty() && !noop; a.shape.len()];
            for &j in axes {
                let d = crate::reduce::axis(j, a.shape.len())?;
                if mask[d] {
                    return Err(Error::Invalid("duplicate reduction axis".into()));
                }
                mask[d] = true;
            }
            let mut shape = Vec::new();
            let mut rows = Vec::new();
            let mut red = Vec::new();
            let mut sr = Vec::new();
            let mut sk = Vec::new();
            for (d, &len) in a.shape.iter().enumerate() {
                let stride = volume(&a.shape[d + 1..])?;
                if mask[d] {
                    red.push(len);
                    sk.push(stride);
                    if *keep {
                        shape.push(1)
                    }
                } else {
                    rows.push(len);
                    sr.push(stride);
                    shape.push(len);
                }
            }
            let base = coordinate(&rows, &sr, "i")?;
            let j = coordinate(&red, &sk, "k")?;
            let count = volume(&red)?;
            let (init, update, end) = match kind {
                Sum => ("0.0", "acc+=x;", "acc".into()),
                Mean => ("0.0", "acc+=x;", format!("acc/f32({count}u)")),
                Min => ("bitcast<f32>(0x7f800000u)", "acc=min(acc,x);", "acc".into()),
                Max => ("bitcast<f32>(0xff800000u)", "acc=max(acc,x);", "acc".into()),
                Prod => ("1.0", "acc*=x;", "acc".into()),
                L1 => ("0.0", "acc+=abs(x);", "acc".into()),
                L2 => ("0.0", "acc+=x*x;", "sqrt(acc)".into()),
                SumSquare => ("0.0", "acc+=x*x;", "acc".into()),
                LogSum => ("0.0", "acc+=x;", "log(acc)".into()),
                LogSumExp => return Err(Error::Unsupported("GPU ReduceLogSumExp".into())),
            };
            return gpu.dispatch(&args[..1],shape,&format!("let base={base};var acc={init};for(var k=0u;k<{count}u;k++){{let x=a0[base+({j})];{update}}}dst[i]={end};"));
        }
        Op::Softmax { axis, log, flatten } => {
            let d = crate::reduce::axis(*axis, a.shape.len())?;
            let step = if *flatten {
                1
            } else {
                volume(&a.shape[d + 1..])?
            }
            .max(1);
            let width = if *flatten {
                volume(&a.shape[d..])?
            } else {
                a.shape[d]
            }
            .max(1);
            let rows = volume(&a.shape)? / width;
            let stats=gpu.dispatch(args,vec![rows,2],&format!(
                "let row=i/2u;let base=(row/{step}u)*{width}u*{step}u+row%{step}u;
                 var m=bitcast<f32>(0xff800000u);for(var j=0u;j<{width}u;j++){{m=max(m,a0[base+j*{step}u]);}}
                 if i%2u==0u {{ dst[i]=m; }}else{{var s=0.0;for(var j=0u;j<{width}u;j++){{s+=exp(a0[base+j*{step}u]-m);}}dst[i]=s;}}"))?;
            let row = format!("let j=(i/{step}u/{width}u*{step}u+i%{step}u)*2u;");
            if *log {
                // Preserve the centered logits across the driver's fast-math reassociation.
                let shifted = gpu.dispatch(
                    &[a, &stats],
                    a.shape.clone(),
                    &format!("{row}dst[i]=a0[i]-a1[j];"),
                )?;
                return gpu.dispatch(
                    &[&shifted, &stats],
                    a.shape.clone(),
                    &format!("{row}dst[i]=a0[i]-log(a1[j+1u]);"),
                );
            }
            return gpu.dispatch(
                &[a, &stats],
                a.shape.clone(),
                &format!("{row}dst[i]=exp(a0[i]-a1[j])/a1[j+1u];"),
            );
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
    if let Some((f, a, b)) = tail {
        body = format!("{{{body}}} {{let x=dst[i]; dst[i]={};}}", unary(f, a, b));
    }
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
