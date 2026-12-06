use burn_core as burn;

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor};
use burn_optim::{GradientsParams, Optimizer, SgdConfig};

#[derive(Module, Debug)]
struct Toy {
    w: Param<Tensor<2>>,
}

impl Toy {
    fn new(device: &Device) -> Self {
        let w = Tensor::<2>::from_data([[0.7f32]], device).require_grad();
        Self {
            w: Param::from_tensor(w),
        }
    }

    /// u = t*w + (m*w)^2
    fn forward(&self, t: Tensor<2>, m: Tensor<2>) -> Tensor<2> {
        let w = self.w.val();
        let tw = t * w.clone();
        let mw = m * w;
        tw + mw.clone() * mw
    }
}

fn data(device: &Device) -> (Tensor<2>, Tensor<2>) {
    let t = Tensor::<2>::from_data([[0.1f32], [0.2], [0.3], [0.4]], device).require_grad();
    let m = Tensor::<2>::from_data([[0.5f32], [-0.2], [0.7], [0.1]], device).require_grad();
    (t, m)
}

/// u_t = w, u_m = 2 m w^2, u_mm = 2 w^2, loss = sum((u_t + u_m + u_mm)^2)
fn analytic(w: f32) -> f32 {
    let m = [0.5f32, -0.2, 0.7, 0.1];
    let mut total = 0.0;
    for mi in m {
        let s = w + 2.0 * mi * w * w + 2.0 * w * w;
        let ds = 1.0 + 4.0 * mi * w + 4.0 * w;
        total += 2.0 * s * ds;
    }
    total
}

fn hod_loss(model: &Toy, device: &Device) -> Tensor<2> {
    let lifted = model.clone().push_levels(2);
    let (t1, m1) = data(device);
    let t = t1.push_level().push_level();
    let m = m1.push_level().push_level();

    let u = lifted.forward(t.clone(), m.clone());
    let g1 = u.sum().backward();
    let u_t = t.grad(&g1).expect("u_t").drop_level();
    let u_m = m.grad(&g1).expect("u_m");
    let u_m_low = u_m.clone().drop_level();
    let u_mm = m.grad(&u_m.backward()).expect("u_mm");

    let sum = u_t + u_m_low + u_mm;
    sum.clone() * sum
}

#[test]
fn hod_roundtrip() {
    let device = Device::flex().autodiff();
    let model = Toy::new(&device);

    let lifted = model.clone().push_levels(2);
    assert_eq!(lifted.w.id, model.w.id, "ParamId must survive map");

    let loss = hod_loss(&model, &device).sum();
    let grads = loss.backward();
    let gp = GradientsParams::from_grads(grads, &model);
    let g = gp.get::<2>(model.w.id).expect("gradient for original param");
    let g = g.sum().into_scalar::<f32>();

    println!("grad {g} analytic {}", analytic(0.7));
    assert!((g - analytic(0.7)).abs() < 1e-3, "grad {g} != {}", analytic(0.7));

    let mut optim = SgdConfig::new().init();
    let before = model.w.val().sum().into_scalar::<f32>();
    let model = optim.step(0.1, model, gp);
    let after = model.w.val().sum().into_scalar::<f32>();
    println!("w {before} -> {after}");
    assert!((after - before).abs() > 1e-6, "parameter did not move");

    // Second step from the updated model, with a fresh push.
    let loss = hod_loss(&model, &device).sum();
    let grads = loss.backward();
    let gp = GradientsParams::from_grads(grads, &model);
    let g2 = gp.get::<2>(model.w.id).expect("gradient after update");
    let g2 = g2.sum().into_scalar::<f32>();
    println!("grad2 {g2} analytic {}", analytic(after));
    assert!((g2 - analytic(after)).abs() < 1e-3, "grad2 {g2} != {}", analytic(after));
}

#[test]
fn scoped_grad_pure() {
    use burn_tensor::grad;

    let device = Device::flex().autodiff();
    let x = Tensor::<2>::from_data([[2.0f32]], &device).require_grad();

    let d1 = grad(|x| (x.clone() * x).sum(), &x);
    let d2 = grad(|x| grad(|x| (x.clone() * x).sum(), &x).sum(), &x);

    let d1v = d1.sum().into_scalar::<f32>();
    let d2v = d2.sum().into_scalar::<f32>();
    println!("d1 {d1v} d2 {d2v}");
    assert!((d1v - 4.0).abs() < 1e-5);
    assert!((d2v - 2.0).abs() < 1e-5);
}

#[test]
fn scoped_grad_model() {
    use burn_tensor::grad;

    let device = Device::flex().autodiff();
    let model = Toy::new(&device);
    let (t, m) = data(&device);

    // grad pushes only the input; the model's params stay at the base level.
    let u_m = grad(|m| model.forward(t.clone(), m).sum(), &m);
    println!("u_m {:?}", u_m.sum().into_scalar::<f32>());
}

#[test]
fn scoped_grad_residual() {
    use burn_tensor::grad;

    let device = Device::flex().autodiff();
    let model = Toy::new(&device);
    let (t, m) = data(&device);

    let f = |t: Tensor<2>, m: Tensor<2>| model.forward(t, m).sum();
    let u_m = |t: Tensor<2>, m: Tensor<2>| grad(|m| f(t.clone(), m), &m);
    let u_t = grad(|t| f(t, m.clone()), &t);
    let u_mm = grad(|m| u_m(t.clone(), m).sum(), &m);

    println!(
        "tracked: u_t {} u_m {} u_mm {}",
        u_t.is_tracked(),
        u_m(t.clone(), m.clone()).is_tracked(),
        u_mm.is_tracked()
    );

    let loss = {
        let s = u_t + u_m(t.clone(), m.clone()) + u_mm;
        s.clone() * s
    }
    .sum();

    let grads = loss.backward();
    let gp = GradientsParams::from_grads(grads, &model);
    let g = gp
        .get::<2>(model.w.id)
        .expect("grad")
        .sum()
        .into_scalar::<f32>();
    println!("scoped grad {g} analytic {}", analytic(0.7));
    assert!((g - analytic(0.7)).abs() < 1e-3, "grad {g} != {}", analytic(0.7));
}

#[test]
fn scoped_grad_d2_reaches_params() {
    use burn_tensor::grad;

    let device = Device::flex().autodiff();
    let w = Tensor::<2>::from_data([[0.7f32]], &device).require_grad();
    let x = Tensor::<2>::from_data([[0.5f32], [-0.2]], &device).require_grad();

    let f = |x: Tensor<2>| {
        let p = x * w.clone();
        (p.clone() * p).sum()
    };
    let d2 = grad(|x| grad(f, &x).sum(), &x);
    let loss = {
        let s = d2;
        s.clone() * s
    }
    .sum();
    let grads = loss.backward();
    let g = w
        .grad(&grads)
        .expect("d2 loss should reach w")
        .sum()
        .into_scalar::<f32>();
    println!("d2 grad {g} analytic 10.976");
    assert!((g - 10.976).abs() < 1e-3, "grad {g}");
}


fn forward_sum(model: &Toy, t: Tensor<2>, m: Tensor<2>) -> Tensor<1> {
    model.forward(t, m).sum()
}

fn scoped_loss(model: &Toy, device: &Device) -> Tensor<1> {
    use burn_tensor::grad;

    let (t, m) = data(device);
    let u_m = |t: Tensor<2>, m: Tensor<2>| grad(|m| forward_sum(model, t.clone(), m), &m);
    let u_t = grad(|t| forward_sum(model, t, m.clone()), &t);
    let u_mm = grad(|m| u_m(t.clone(), m).sum(), &m);
    let s = u_t + u_m(t.clone(), m.clone()) + u_mm;
    (s.clone() * s).sum()
}

#[test]
fn scoped_grad_roundtrip() {
    let device = Device::flex().autodiff();
    let mut model = Toy::new(&device);

    let loss = scoped_loss(&model, &device);
    let grads = loss.backward();
    let gp = GradientsParams::from_grads(grads, &model);
    let g = gp
        .get::<2>(model.w.id)
        .expect("grad")
        .sum()
        .into_scalar::<f32>();
    println!("scoped roundtrip grad {g} analytic {}", analytic(0.7));
    assert!((g - analytic(0.7)).abs() < 1e-3);

    let mut optim = SgdConfig::new().init();
    model = optim.step(0.1, model, gp);
    let after = model.w.val().sum().into_scalar::<f32>();

    let loss = scoped_loss(&model, &device);
    let grads = loss.backward();
    let gp = GradientsParams::from_grads(grads, &model);
    let g2 = gp
        .get::<2>(model.w.id)
        .expect("grad2")
        .sum()
        .into_scalar::<f32>();
    println!("scoped roundtrip grad2 {g2} analytic {}", analytic(after));
    assert!((g2 - analytic(after)).abs() < 1e-3);
}

#[derive(Module, Debug)]
struct MatToy {
    w: Param<Tensor<2>>,
}

impl MatToy {
    fn new(device: &Device) -> Self {
        let w = Tensor::<2>::from_data([[0.7f32], [0.2]], device).require_grad();
        Self {
            w: Param::from_tensor(w),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let p = x.matmul(self.w.val());
        p.clone() * p
    }
}

#[test]
fn scoped_grad_matmul() {
    use burn_tensor::grad;

    let device = Device::flex().autodiff();
    let model = MatToy::new(&device);
    let x = Tensor::<2>::from_data(
        [[0.5f32, 0.1], [0.2, 0.3], [0.4, 0.2], [0.1, 0.5]],
        &device,
    )
    .require_grad();

    let f = |x: Tensor<2>| model.forward(x).sum();
    let d2 = grad(|x| grad(f, &x).sum(), &x);
    let loss = {
        let s = d2;
        s.clone() * s
    }
    .sum();
    let grads = loss.backward();
    let g = model
        .w
        .val()
        .grad(&grads)
        .expect("matmul d2 loss should reach w")
        .sum()
        .into_scalar::<f32>();
    println!("matmul grad {g} analytic 53.856");
    assert!((g - 53.856).abs() < 1e-3, "grad {g}");
}

#[test]
#[ignore = "level bridging not implemented; see SPIKE.md"]
fn cross_level_add_deepest() {
    let device = Device::flex().autodiff();
    let model = Toy::new(&device);
    let (t1, m1) = data(&device);
    let t = t1.push_level().push_level();
    let m = m1.push_level().push_level();

    let u = model.forward(t.clone(), m.clone());
    let g1 = u.sum().backward();
    let u_t = t.grad(&g1).expect("u_t");
    let u_m = m.grad(&g1).expect("u_m");
    let u_mm = m.grad(&u_m.backward()).expect("u_mm");
    println!("levels: u_t tracked {} u_mm tracked {}", u_t.is_tracked(), u_mm.is_tracked());

    let residual = u_t + u_mm; // promotion to the deeper level
    let loss = {
        let s = residual;
        s.clone() * s
    }
    .sum();
    let grads = loss.backward();
    let gp = GradientsParams::from_grads(grads, &model);
    let g = gp.get::<2>(model.w.id).map(|t| t.sum().into_scalar::<f32>());
    println!("deepest grad {g:?} analytic {}", analytic(0.7));
}

fn forward_sum2(model: &Toy, t: Tensor<2>, m: Tensor<2>) -> Tensor<1> {
    model.forward(t, m).sum()
}

#[test]
fn scoped_grad_independent_scopes() {
    use burn_tensor::grad;

    let device = Device::flex().autodiff();
    let model = Toy::new(&device);
    let (t, m) = data(&device);

    // Two independent scopes: neither uses the other's intermediate.
    let u_t = grad(|t| forward_sum2(&model, t, m.clone()), &t);
    let u_m = grad(|m| forward_sum2(&model, t.clone(), m), &m);

    let loss = {
        let s = u_t + u_m;
        s.clone() * s
    }
    .sum();
    let grads = loss.backward();
    let gp = GradientsParams::from_grads(grads, &model);
    let g = gp
        .get::<2>(model.w.id)
        .expect("independent scopes should reach w")
        .sum()
        .into_scalar::<f32>();
    println!("independent grad {g} analytic 16.40352");
    assert!((g - 16.40352).abs() < 1e-3, "grad {g}");
}

#[derive(Module, Debug)]
struct Mlp {
    w1: Param<Tensor<2>>,
    w2: Param<Tensor<2>>,
}

impl Mlp {
    fn new(device: &Device) -> Self {
        let w1 = Tensor::<2>::from_data(
            [[0.1f32, -0.2, 0.3], [0.4, 0.2, -0.1]],
            device,
        )
        .require_grad();
        let w2 = Tensor::<2>::from_data([[0.5f32], [-0.3], [0.2]], device).require_grad();
        Self {
            w1: Param::from_tensor(w1),
            w2: Param::from_tensor(w2),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let h = burn_tensor::activation::sigmoid(x.matmul(self.w1.val()));
        h.matmul(self.w2.val())
    }
}

fn mlp_sum(model: &Mlp, x: Tensor<2>) -> Tensor<1> {
    model.forward(x).sum()
}

#[test]
fn scoped_grad_mlp() {
    use burn_tensor::grad;

    let device = Device::flex().autodiff();
    let model = Mlp::new(&device);
    let x = Tensor::<2>::from_data(
        [[0.5f32, 0.1], [0.2, 0.3], [0.4, 0.2], [0.1, 0.5]],
        &device,
    )
    .require_grad();

    let u_t = grad(|x| mlp_sum(&model, x), &x);
    let u_mm = grad(|x| grad(|x| mlp_sum(&model, x), &x).sum(), &x);
    let loss = {
        let s = u_t + u_mm;
        s.clone() * s
    }
    .sum();
    let grads = loss.backward();
    let gp = GradientsParams::from_grads(grads, &model);

    let g1 = gp
        .get::<2>(model.w1.id)
        .expect("w1 gradient")
        .sum()
        .into_scalar::<f32>();
    let g2 = gp
        .get::<2>(model.w2.id)
        .expect("w2 gradient")
        .sum()
        .into_scalar::<f32>();
    println!("mlp grads {g1} {g2}");
    assert!(g1.is_finite() && g1.abs() > 1e-6);
    assert!(g2.is_finite() && g2.abs() > 1e-6);
}

#[test]
fn cross_level_promotion_semantics() {
    let device = Device::flex().autodiff();
    let w1 = Tensor::<2>::from_data([[0.7f32]], &device).require_grad();
    let w2 = w1.clone().push_level().require_grad();
    let x = Tensor::<2>::from_data([[2.0f32]], &device);

    let a = x * w2.clone(); // L2, depends on w2
    let b = w1.clone();     // L1, tracked
    let c = a + b;          // promotes b to L2
    let loss = c.sum();
    let grads = loss.backward();

    let g2 = w2.grad(&grads).is_some();
    let g1 = w1.grad(&grads).is_some();
    println!("promotion semantics: w2 grad {g2}, w1 grad {g1}");
    assert!(g2, "the deeper term is differentiated");
    assert!(!g1, "the promoted lower term is a constant at the deeper level");
}
