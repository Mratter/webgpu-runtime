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
        Op::IndexGradient(op, shape) => {
            let meta = args[1..]
                .iter()
                .map(|v| {
                    Ok(crate::tensor::Tensor {
                        shape: v.shape.clone(),
                        data: crate::tensor::Data::I64(v.integers.clone().ok_or_else(|| {
                            Error::Unsupported("device-only gradient indices".into())
                        })?),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let (starts, positions) = crate::adjoint::reverse_indices(
                op,
                shape,
                &meta.iter().collect::<Vec<_>>(),
                &a.shape,
            )?;
            let upload = |ids: Vec<u32>| {
                gpu.upload(&crate::tensor::Tensor {
                    shape: vec![ids.len()],
                    data: crate::tensor::Data::F32(ids.into_iter().map(f32::from_bits).collect()),
                })
            };
            let starts = upload(starts)?;
            let positions = upload(positions)?;
            return gpu.dispatch(&[a,&starts,&positions],shape.clone(),"var sum=0.;for(var j=bitcast<u32>(a1[i]);j<bitcast<u32>(a1[i+1u]);j++){sum+=a0[bitcast<u32>(a2[j])];}dst[i]=sum;");
        }
        Op::Trilu { upper } => {
            let [.., rows, cols] = a.shape.as_slice() else {
                return Err(Error::Invalid("Trilu rank".into()));
            };
            let k = if let Some(v) = args.get(1) {
                if !matches!(v.shape.as_slice(), [] | [1]) {
                    return Err(Error::Invalid("Trilu diagonal shape".into()));
                }
                v.integers
                    .as_ref()
                    .ok_or_else(|| Error::Unsupported("device-only Trilu diagonal".into()))?[0]
            } else {
                0
            };
            let op = if *upper { ">=" } else { "<=" };
            let k = k.clamp(i64::from(i32::MIN) + 1, i64::from(i32::MAX));
            return Ok(gpu
                .dispatch(
                    &[&a.words()],
                    a.shape.clone(),
                    &format!(
                        "let diag=i32(i%{}u)-i32(i/{}u%{}u);dst[i]=select(0.,a0[i],diag{op}{k}i);",
                        cols.max(&1),
                        cols.max(&1),
                        rows.max(&1)
                    ),
                )?
                .with_dtype(a.dtype));
        }
        Op::Clip {
            min_attr,
            max_attr,
            has_min,
        } => {
            if args[1..]
                .iter()
                .any(|v| !v.shape.is_empty() || v.dtype != a.dtype)
            {
                return Err(Error::Invalid("Clip bound".into()));
            }
            let lo = if *has_min {
                "a1[0]".into()
            } else {
                format!("from_bits({}u)", min_attr.to_bits())
            };
            let last = 1 + usize::from(*has_min);
            let hi = if args.len() > last {
                format!("a{last}[0]")
            } else {
                format!("from_bits({}u)", max_attr.to_bits())
            };
            (
                a.shape.clone(),
                format!("dst[i]=min(max(a0[i],{lo}),{hi});"),
            )
        }
        Op::Tile => {
            let repeats = args[1].int_vector()?;
            if repeats.len() != a.shape.len() {
                return Err(Error::Invalid("Tile repeats rank".into()));
            }
            let mut shape = Vec::new();
            for (&d, &n) in a.shape.iter().zip(repeats) {
                shape.push(
                    usize::try_from(n)
                        .ok()
                        .and_then(|n| d.checked_mul(n))
                        .ok_or_else(|| Error::Invalid("Tile dimension".into()))?,
                );
            }
            let mut terms = vec!["0u".to_owned()];
            for (d, &width) in a.shape.iter().enumerate() {
                let step = volume(&shape[d + 1..])?.max(1);
                let stride = volume(&a.shape[d + 1..])?;
                terms.push(format!("(i/{step}u%{}u)*{stride}u", width.max(1)));
            }
            return Ok(gpu
                .dispatch(
                    &[&a.words()],
                    shape,
                    &format!("dst[i]=a0[{}];", terms.join("+")),
                )?
                .with_dtype(a.dtype));
        }
        Op::Variadic { binary, mean } => {
            if args.iter().any(|v| v.dtype != 1) {
                return Err(Error::Unsupported("GPU variadic type".into()));
            }
            let mut shape = a.shape.clone();
            for v in &args[1..] {
                shape = broadcast(&shape, &v.shape)?;
            }
            let mut expr = String::new();
            for (j, v) in args.iter().enumerate() {
                let val = format!("a{j}[{}]", index(&v.shape, &shape, "i")?);
                expr = if j == 0 {
                    val
                } else {
                    match binary {
                        Binary::Max => format!("max({expr},{val})"),
                        Binary::Min => format!("min({expr},{val})"),
                        Binary::Add => format!("({expr}+{val})"),
                        _ => return Err(Error::Unsupported("GPU variadic op".into())),
                    }
                };
            }
            if *mean {
                expr = format!("{expr}/f32({}u)", args.len());
            }
            (shape, format!("dst[i]={expr};"))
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
            // Keep four adjacent columns in registers and reuse each right-hand
            // load across four rows. The scalar kernel handles ragged matrices.
            if m.is_multiple_of(4) && n.is_multiple_of(4) && m >= 4 && n >= 16 && k >= 16 {
                let body = format!(
                    "
                    let batch=i/{tiles}u;
                    let row=i/{tile_cols}u%{tile_rows}u*4u;
                    let col=i%{tile_cols}u*4u;
                    let l=(({ai})*{m}u+row)*{k}u;
                    let r=({bi})*{k}u*{n}u+col;
                    var sums:array<vec4<f32>,4>;
                    for(var j=0u;j<{k}u;j++){{
                        let b=r+j*{n}u;
                        let v=vec4<f32>(a1[b],a1[b+1u],a1[b+2u],a1[b+3u]);
                        for(var h=0u;h<4u;h++){{sums[h]+=a0[l+h*{k}u+j]*v;}}
                    }}
                    for(var h=0u;h<4u;h++){{
                        let o=((batch*{m}u+row+h)*{n}u)+col;
                        for(var w=0u;w<4u;w++){{dst[o+w]=sums[h][w];}}
                    }}",
                    tiles = m / 4 * (n / 4),
                    tile_rows = m / 4,
                    tile_cols = n / 4
                );
                return gpu.dispatch_blocks(args, shape, &body, 16);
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
            elements: true,
        } => {
            let d = crate::reduce::axis(*axis, a.shape.len())?;
            let id = &args[1];
            let indices = id
                .integers
                .as_ref()
                .ok_or_else(|| Error::Unsupported("device-only gather indices".into()))?;
            if a.shape.len() != id.shape.len()
                || a.shape
                    .iter()
                    .zip(&id.shape)
                    .enumerate()
                    .any(|(j, (x, y))| j != d && y > x)
            {
                return Err(Error::Invalid("GatherElements shape".into()));
            }
            let mut strides = broadcast_strides(&a.shape, &a.shape)?;
            let step = strides[d];
            strides[d] = 0;
            let offsets = indices
                .iter()
                .enumerate()
                .map(|(j, &v)| {
                    let at = crate::tensor::offset(j, &id.shape, &strides)
                        + crate::reduce::axis(v, a.shape[d])? * step;
                    Ok(f32::from_bits(u32::try_from(at).map_err(|_| {
                        Error::Unsupported("GPU gather offset".into())
                    })?))
                })
                .collect::<Result<Vec<_>>>()?;
            let table = gpu.upload(&crate::tensor::Tensor {
                shape: id.shape.clone(),
                data: crate::tensor::Data::F32(offsets),
            })?;
            return Ok(gpu
                .dispatch(
                    &[&a.words(), &table],
                    id.shape.clone(),
                    "dst[i]=a0[bitcast<u32>(a1[i])];",
                )?
                .with_dtype(a.dtype));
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
        Op::CastLike => return execute(gpu, &Op::Cast(i64::from(args[1].dtype)), &args[..1], None),
        Op::Cast(to) if *to == i64::from(a.dtype) => return Ok(a.clone()),
        Op::Cast(1) if a.dtype == 9 || a.dtype == 7 => {
            return gpu.dispatch(&[&a.words()], a.shape.clone(), "dst[i]=a0[i];");
        }
        Op::Cast(9) if a.dtype == 1 || a.dtype == 7 => {
            return Ok(gpu
                .dispatch(
                    &[&a.words()],
                    a.shape.clone(),
                    "dst[i]=select(0.0,1.0,a0[i]!=0.0);",
                )?
                .with_dtype(9));
        }
        Op::Compare(f) if a.dtype == args[1].dtype => {
            use crate::ir::Compare::*;
            let cmp = match f {
                Equal => "==",
                Less => "<",
                LessOrEqual => "<=",
                Greater => ">",
                GreaterOrEqual => ">=",
            };
            let shape = broadcast(&a.shape, &args[1].shape)?;
            let x = index(&a.shape, &shape, "i")?;
            let y = index(&args[1].shape, &shape, "i")?;
            return Ok(gpu
                .dispatch(
                    &[&a.words(), &args[1].words()],
                    shape,
                    &format!("dst[i]=select(0.0,1.0,a0[{x}]{cmp}a1[{y}]);"),
                )?
                .with_dtype(9));
        }
        Op::Not if a.dtype == 9 => {
            return Ok(gpu
                .dispatch(
                    &[&a.words()],
                    a.shape.clone(),
                    "dst[i]=select(0.,1.,a0[i]==0.);",
                )?
                .with_dtype(9));
        }
        Op::IsNaN if a.dtype == 1 => {
            return Ok(gpu
                .dispatch(
                    &[a],
                    a.shape.clone(),
                    "dst[i]=select(0.,1.,(bitcast<u32>(a0[i])&0x7fffffffu)>0x7f800000u);",
                )?
                .with_dtype(9));
        }
        Op::Logical(f) if a.dtype == 9 && args[1].dtype == 9 => {
            let shape = broadcast(&a.shape, &args[1].shape)?;
            let left = index(&a.shape, &shape, "i")?;
            let right = index(&args[1].shape, &shape, "i")?;
            let op = match f {
                crate::ir::Logical::And => "&&",
                crate::ir::Logical::Or => "||",
                crate::ir::Logical::Xor => "!=",
            };
            return Ok(gpu
                .dispatch(
                    &[&a.words(), &args[1].words()],
                    shape,
                    &format!("dst[i]=select(0.,1.,(a0[{left}]!=0.){op}(a1[{right}]!=0.));"),
                )?
                .with_dtype(9));
        }
        Op::Where if a.dtype == 9 && args[1].dtype == args[2].dtype => {
            let shape = broadcast(&a.shape, &broadcast(&args[1].shape, &args[2].shape)?)?;
            let c = index(&a.shape, &shape, "i")?;
            let x = index(&args[1].shape, &shape, "i")?;
            let y = index(&args[2].shape, &shape, "i")?;
            return Ok(gpu
                .dispatch(
                    &[&a.words(), &args[1].words(), &args[2].words()],
                    shape,
                    &format!("dst[i]=select(a2[{y}],a1[{x}],a0[{c}]!=0.0);"),
                )?
                .with_dtype(args[1].dtype));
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
            return Ok(gpu
                .dispatch(&[&a.words()], shape, &format!("dst[i]=a0[{idx}];"))?
                .with_dtype(a.dtype));
        }
        Op::LayerNorm {
            axis: d,
            epsilon,
            rms,
        } => {
            let d = crate::reduce::axis(*d, a.shape.len())?;
            let width = volume(&a.shape[d..])?.max(1);
            let rows = volume(&a.shape[..d])?;
            let mean = if *rms {
                String::new()
            } else {
                format!("for(var k=0u;k<{width}u;k++){{m+=a0[base+k];}}m/=f32({width}u);")
            };
            let stats=gpu.dispatch(&args[..1],vec![rows,2],&format!("let base=i/2u*{width}u;var m=0.0;{mean}
                if i%2u==0u{{dst[i]=m;}}else{{var v=0.0;for(var k=0u;k<{width}u;k++){{let z=a0[base+k]-m;v+=z*z;}}dst[i]=inverseSqrt(v/f32({width}u)+bitcast<f32>({}u));}}",epsilon.to_bits()))?;
            let scale = index(&args[1].shape, &a.shape, "i")?;
            let bias = if args.len() == 3 {
                format!("+a2[{}]", index(&args[2].shape, &a.shape, "i")?)
            } else {
                String::new()
            };
            let mut buffers = args.to_vec();
            let n = buffers.len();
            buffers.push(&stats);
            return gpu.dispatch(
                &buffers,
                a.shape.clone(),
                &format!(
                    "let j=i/{width}u*2u;dst[i]=(a0[i]-a{n}[j])*a{n}[j+1u]*a1[{scale}]{bias};"
                ),
            );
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
        Op::Expand => {
            let sizes = args[1]
                .int_vector()?
                .iter()
                .map(|&x| {
                    usize::try_from(x).map_err(|_| Error::Invalid("negative Expand size".into()))
                })
                .collect::<Result<Vec<_>>>()?;
            let shape = broadcast(&a.shape, &sizes)?;
            let idx = index(&a.shape, &shape, "i")?;
            return Ok(gpu
                .dispatch(&[&a.words()], shape, &format!("dst[i]=a0[{idx}];"))?
                .with_dtype(a.dtype));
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
                LogSumExp => {
                    let body = format!(
                        "let base={base};var peak=from_bits(0xff800000u);for(var k=0u;k<{count}u;k++){{peak=max(peak,a0[base+({j})]);}}var acc=0.;for(var k=0u;k<{count}u;k++){{acc+=exp(a0[base+({j})]-peak);}}dst[i]=select(peak+log(acc),peak,abs(peak)==from_bits(0x7f800000u));"
                    );
                    return gpu.dispatch(&args[..1], shape, &body);
                }
            };
            // Bound the length of each f32 sum before combining partial sums.
            if count > 1024 && matches!(kind, Sum | Mean | L1 | L2 | SumSquare | LogSum) {
                let term = match kind {
                    L1 => "abs(x)",
                    L2 | SumSquare => "x*x",
                    _ => "x",
                };
                let body = format!(
                    "let base={base};var acc=0.;for(var block=0u;block<{count}u;block+=64u){{var partial=0.;for(var k=block;k<min(block+64u,{count}u);k++){{let x=a0[base+({j})];partial+={term};}}acc+=partial;}}dst[i]={end};"
                );
                return gpu.dispatch(&args[..1], shape, &body);
            }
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
        Op::PoolGradient {
            window,
            max,
            global,
            ceil,
            pad,
        } => {
            let [_, _, dims @ ..] = a.shape.as_slice() else {
                return Err(Error::Invalid("pool gradient rank".into()));
            };
            let plan = crate::pool::PoolAdjoint::new(window, dims, *global, *ceil, *pad)?;
            let upload = |data: Vec<f32>| {
                gpu.upload(&crate::tensor::Tensor {
                    shape: vec![data.len()],
                    data: crate::tensor::Data::F32(data),
                })
            };
            let starts = upload(plan.starts.into_iter().map(f32::from_bits).collect())?;
            let positions = upload(plan.positions.into_iter().map(f32::from_bits).collect())?;
            let output = plan.fractions.len();
            let input = volume(dims)?.max(1);
            let extra = if *max {
                spatial(gpu, &[a], window, Some((true, *global, *ceil, *pad)), true)?
            } else {
                upload(plan.fractions)?
            };
            let add = if *max {
                "if bitcast<u32>(a3[base+j])==pos{sum+=a0[base+j];}"
            } else {
                "sum+=a0[base+j]*a3[j];"
            };
            return gpu.dispatch(&[args[1],&starts,&positions,&extra],a.shape.clone(),&format!("let pos=i%{input}u;let base=i/{input}u*{output}u;var sum=0.;for(var k=bitcast<u32>(a1[pos]);k<bitcast<u32>(a1[pos+1u]);k++){{let j=bitcast<u32>(a2[k]);{add}}}dst[i]=sum;"));
        }
        Op::ConvGradient(spec, wrt) => return convolution_gradient(gpu, args, spec, *wrt),
        Op::Conv(spec) => return spatial(gpu, args, spec, None, false),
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
                false,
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
    winner: bool,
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
        let update = if winner {
            body += "var win=0u;var seen=false;";
            "if !seen || x>acc{acc=x;win=at;seen=true;}"
        } else if max {
            "acc=max(acc,x);"
        } else {
            "acc+=x;"
        };
        body += &format!(
            "for(var tap=0u;tap<{taps}u;tap++){{{coords} if inside {{let x=a0[(batch*{f}u+f)*{plane}u+at]; {update} }} if {} {{count++;}} }}",
            if pad { "padded" } else { "inside" }
        );
        body += if winner {
            "dst[i]=bitcast<f32>(win);"
        } else if max {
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

fn convolution_gradient(
    gpu: &Gpu,
    args: &[&Value],
    spec: &crate::conv::Conv,
    wrt: usize,
) -> Result<Value> {
    let [batch, channels, input @ ..] = args[0].shape.as_slice() else {
        return Err(Error::Invalid("Conv gradient rank".into()));
    };
    let [filters, per, kernel @ ..] = args[1].shape.as_slice() else {
        return Err(Error::Invalid("Conv gradient weights".into()));
    };
    let w = spec.window(input, kernel, false)?;
    let plane = volume(input)?.max(1);
    let out = volume(&w.shape)?.max(1);
    let taps = volume(kernel)?;
    if spec.groups == 0
        || per.checked_mul(spec.groups) != Some(*channels)
        || filters % spec.groups != 0
        || args[2].shape != [[*batch, *filters].as_slice(), &w.shape].concat()
    {
        return Err(Error::Invalid("Conv gradient dimensions".into()));
    }
    let fpg = filters / spec.groups;
    let pp = (*per).max(1);
    let mut body = String::new();
    let (buffers, target) = if wrt == 0 {
        body+=&format!("let plane_id=i/{plane}u;let n=plane_id/{}u;let ch=plane_id%{}u;let c=ch%{pp}u;let group=ch/{pp}u;var sum=0.0;
          for(var tap=0u;tap<{taps}u;tap++){{var valid=true;var pos=0u;",channels.max(&1),channels.max(&1));
        for d in 0..input.len() {
            body += &format!(
                "let s{d}=i32(i/{}u%{}u)+{}i-i32(tap/{}u%{}u)*{}i;
              valid=valid && s{d}>=0 && s{d}%{}i==0 && s{d}/{}i<{}i; pos=pos*{}u+u32(s{d}/{}i);",
                volume(&input[d + 1..])?.max(1),
                input[d].max(1),
                w.starts[d],
                volume(&kernel[d + 1..])?,
                kernel[d],
                w.dilations[d],
                w.strides[d],
                w.strides[d],
                w.shape[d],
                w.shape[d],
                w.strides[d]
            );
        }
        body += &format!(
            "if valid {{for(var j=0u;j<{fpg}u;j++){{ let f=group*{fpg}u+j;sum+=a0[(f*{per}u+c)*{taps}u+tap]*a1[(n*{filters}u+f)*{out}u+pos];}}}} }}dst[i]=sum;"
        );
        ([args[1], args[2]], args[0])
    } else {
        body+=&format!("let tap=i%{taps}u;let f=i/{taps}u/{pp}u;let c=f/{}u*{per}u+i/{taps}u%{pp}u;var sum=0.0;
          for(var pos=0u;pos<{}u;pos++){{var valid=true;var at=0u;",fpg.max(1),volume(&w.shape)?);
        for d in 0..input.len() {
            body += &format!(
                "let p{d}=i32(pos/{}u%{}u*{}u+tap/{}u%{}u*{}u)-{}i;
             valid=valid && p{d}>=0 && p{d}<{}i;at=at*{}u+u32(p{d});",
                volume(&w.shape[d + 1..])?.max(1),
                w.shape[d].max(1),
                w.strides[d],
                volume(&kernel[d + 1..])?,
                kernel[d],
                w.dilations[d],
                w.starts[d],
                input[d],
                input[d]
            );
        }
        body += &format!(
            "if valid {{for(var n=0u;n<{batch}u;n++){{sum+=a0[(n*{channels}u+c)*{plane}u+at]*a1[(n*{filters}u+f)*{out}u+pos];}}}} }}dst[i]=sum;"
        );
        ([args[0], args[2]], args[1])
    };
    gpu.dispatch(&buffers, target.shape.clone(), &body)
}
