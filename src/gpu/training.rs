use super::*;
use crate::train::Optimizer;

pub(crate) struct DeviceTraining {
    gpu: Gpu,
    weights: HashMap<String, Value>,
    moments: Vec<(Value, Value)>,
}

impl DeviceTraining {
    pub(crate) fn new(
        device: &Gpu,
        program: &Program,
        names: &[String],
        moments: &[(Vec<f32>, Vec<f32>)],
        optimizer: Optimizer,
    ) -> Result<Self> {
        let gpu = Gpu::from_handles(
            device.device.clone(),
            device.queue.clone(),
            device.adapter.clone(),
        );
        let weights = program
            .initializers
            .iter()
            .map(|(name, t)| {
                // Mutable parameters must never be folded from a stale host copy.
                let value = if names.contains(name) {
                    gpu.upload(t)?
                } else {
                    gpu.constant(t)?
                };
                Ok((name.clone(), value))
            })
            .collect::<Result<_>>()?;
        let mut state = Vec::new();
        if matches!(optimizer, Optimizer::AdamW { .. }) {
            for (i, name) in names.iter().enumerate() {
                let shape = &program.initializers[name].shape;
                let make = |values: Option<&Vec<f32>>| {
                    gpu.upload(&Tensor {
                        shape: shape.clone(),
                        data: Data::F32(match values {
                            Some(v) => v.clone(),
                            None => vec![0.; volume(shape)?],
                        }),
                    })
                };
                let m = make(moments.get(i).map(|p| &p.0))?;
                let v = if moments.is_empty() {
                    m.clone()
                } else {
                    make(Some(&moments[i].1))?
                };
                state.push((m, v));
            }
        }
        Ok(Self {
            gpu,
            weights,
            moments: state,
        })
    }

    pub(crate) fn on(&self, other: &Gpu) -> bool {
        self.gpu.device == other.device
    }

    pub(crate) async fn restore(
        &self,
        program: &mut Program,
        names: &[String],
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let buffers: Vec<_> = names
            .iter()
            .map(|n| &self.weights[n])
            .chain(self.moments.iter().flat_map(|(m, v)| [m, v]))
            .collect();
        let mut tensors = self.gpu.download_many(&buffers).await?.into_iter();
        for name in names {
            program
                .initializers
                .insert(name.clone(), tensors.next().unwrap());
        }
        Ok(self
            .moments
            .iter()
            .map(|_| {
                let Data::F32(m) = tensors.next().unwrap().data else {
                    unreachable!()
                };
                let Data::F32(v) = tensors.next().unwrap().data else {
                    unreachable!()
                };
                (m, v)
            })
            .collect())
    }

    pub(crate) async fn step(
        &mut self,
        program: &Program,
        names: &[String],
        batch: Vec<Tensor>,
        optimizer: Optimizer,
        step: u32,
    ) -> Result<f32> {
        let gpu = &self.gpu;
        if batch.len() != program.inputs.len() {
            return Err(Error::Invalid("graph input count".into()));
        }
        let inputs = batch
            .iter()
            .map(|t| {
                t.validate()?;
                gpu.upload(t)
            })
            .collect::<Result<_>>()?;
        gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let encoded = (|| {
            let outputs = gpu.encode(
                program,
                inputs,
                Passes::default(),
                None,
                None,
                Some(&self.weights),
            )?;
            let mut checks = vec![outputs[0].clone()];
            let mut next_weights = Vec::new();
            let mut next_moments = Vec::new();
            let corrections = match optimizer {
                Optimizer::AdamW { beta1, beta2, .. } => Some(gpu.upload(&Tensor {
                    shape: vec![2],
                    data: Data::F32(vec![
                        1. - beta1.powf(step as f32),
                        1. - beta2.powf(step as f32),
                    ]),
                })?),
                _ => None,
            };
            for (i, name) in names.iter().enumerate() {
                let w = &self.weights[name];
                let g = &outputs[i + 1];
                if g.dtype != 1 || g.shape != w.shape {
                    return Err(Error::Invalid(format!("invalid gradient for {name}")));
                }
                let n = volume(&g.shape)?;
                let chunks = n.div_ceil(256);
                let flags = gpu.dispatch(&[g],vec![chunks], &format!(
                    "var bad=0u;for(var j=i*256u;j<min(i*256u+256u,{n}u);j++){{bad|=u32((bitcast<u32>(a0[j])&0x7fffffffu)>=0x7f800000u);}}dst[i]=f32(bad);"))?;
                checks.push(gpu.dispatch(
                    &[&flags],
                    vec![],
                    &format!(
                        "var bad=0.;for(var j=0u;j<{chunks}u;j++){{bad=max(bad,a0[j]);}}dst[i]=bad;"
                    ),
                )?);
                let updated = match optimizer {
                    Optimizer::Sgd { lr } => gpu.dispatch(
                        &[w, g],
                        w.shape.clone(),
                        &format!("dst[i]=a0[i]-from_bits({}u)*a1[i];", lr.to_bits()),
                    )?,
                    Optimizer::AdamW {
                        lr,
                        beta1,
                        beta2,
                        decay,
                        epsilon,
                    } => {
                        let moment = |prev: &Value, b: f32, term: &str| {
                            gpu.dispatch(
                                &[prev, g],
                                w.shape.clone(),
                                &format!(
                                    "dst[i]=from_bits({}u)*a0[i]+from_bits({}u)*a1[i]{term};",
                                    b.to_bits(),
                                    (1. - b).to_bits()
                                ),
                            )
                        };
                        let (old_m, old_v) = &self.moments[i];
                        let m = moment(old_m, beta1, "")?;
                        let v = moment(old_v, beta2, "*a1[i]")?;
                        let weight = gpu.dispatch(&[w,&m,&v,corrections.as_ref().unwrap()],w.shape.clone(),
                            &format!("dst[i]=a0[i]*from_bits({}u)-from_bits({}u)*(a1[i]/a3[0])/(sqrt(a2[i]/a3[1])+from_bits({}u));",
                                (1.-lr*decay).to_bits(),lr.to_bits(),epsilon.to_bits()))?;
                        next_moments.push((m, v));
                        weight
                    }
                };
                next_weights.push(updated);
            }
            Ok((checks, next_weights, next_moments))
        })();
        let encoder = gpu.encoder.take();
        if encoded.is_ok()
            && let Some(encoder) = encoder
        {
            gpu.queue.submit([encoder.finish()]);
        }
        if let Some(err) = gpu.device.pop_error_scope().await {
            return Err(Error::Invalid(err.to_string()));
        }
        let (checks, next_weights, next_moments) = encoded?;
        let host = gpu
            .download_many(&checks.iter().collect::<Vec<_>>())
            .await?;
        let Data::F32(loss) = &host[0].data else {
            return Err(Error::Invalid("loss dtype".into()));
        };
        if loss.len() != 1 || !loss[0].is_finite() {
            return Err(Error::Invalid("nonfinite or nonscalar loss".into()));
        }
        for (name, flag) in names.iter().zip(&host[1..]) {
            if !matches!(&flag.data,Data::F32(v) if v.as_slice()==[0.]) {
                return Err(Error::Invalid(format!("invalid gradient for {name}")));
            }
        }
        // Publish the next generation only after every gradient and the loss passed.
        self.weights.extend(names.iter().cloned().zip(next_weights));
        self.moments = next_moments;
        Ok(loss[0])
    }
}
