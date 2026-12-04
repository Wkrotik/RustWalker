use burn::tensor::Device;
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rw_agent::{Agent, AgentConfig};

#[test]
fn separately_created_devices_match() {
    let d1 = Device::flex().autodiff();
    d1.seed(42);
    let a = Agent::new(17, 4, AgentConfig::default(), &d1).unwrap();
    let d2 = Device::flex().autodiff();
    d2.seed(42);
    let b = Agent::new(17, 4, AgentConfig::default(), &d2).unwrap();
    let obs = vec![0.0; 17];
    let mut r1 = ChaCha12Rng::seed_from_u64(5);
    let mut r2 = ChaCha12Rng::seed_from_u64(5);
    let aa = a.act(&obs, &mut r1);
    let bb = b.act(&obs, &mut r2);
    eprintln!("a {:?} {}", aa.raw_actions, aa.value);
    eprintln!("b {:?} {}", bb.raw_actions, bb.value);
    assert_eq!(aa.raw_actions, bb.raw_actions);
    assert_eq!(aa.value.to_bits(), bb.value.to_bits());
}
