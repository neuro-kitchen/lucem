//! lucem's operations as the neuro-kitchen contract describes them, run by kitchen's engine.
//!
//! - [`spec`]: an [`Op`]'s contract description ([`OpSpec`]): its id (`lucem:<tag>`), ports, parameters
//!   with their defaults, margin, family and summary. Generated from the op's own serialized form, so
//!   the catalog and the ops never disagree.
//! - [`LucemOp`]: an [`Op`] as a kitchen-engine [`Operation`], on any [`ImageDomain`]; its parameters
//!   (in level-0 pixels) are scaled to the level walked.
//! - [`engine`]: an engine with every lucem op.
//! - [`run`] and [`preview`]: the engine's, after giving the domain the context the pipeline needs
//!   ([`halo`]): a lucem op's margin depends on its parameters, which the contract's static margin
//!   cannot say.
//! - [`from_spec`]: an older `PipelineSpec` (lucem 0.0.6's `pipeline.json`) as a contract pipeline
//!   and the run settings it held (channels, level, normalisation), converted on open.

use std::collections::BTreeMap;

use kitchen_engine::{
    Call, Cancel, Domain, Endpoint, Engine, EngineError, Graph, Node, OpSpec, Operation, ParamSpec, ParamValue, Piece,
    PortSpec, Progress, RunReport,
};
use lucem_model::{APP, ImageDomain, Value};
use serde_json::{Map, Value as Json};

use crate::ops::{Op, catalog};
use crate::spec::PipelineSpec;

/// The namespace of lucem's op ids (`lucem:gaussian_blur`).
pub const NAMESPACE: &str = "lucem";

/// The contract id of `op` (`lucem:gaussian_blur`).
pub fn op_id(op: &Op) -> String {
    format!("{NAMESPACE}:{}", op.tag())
}

/// The op a contract id names, with its default parameters.
pub fn op_for_id(id: &str) -> Option<Op> {
    id.strip_prefix(NAMESPACE).and_then(|t| t.strip_prefix(':')).and_then(Op::by_tag)
}

/// The output port's name: its type's (`image`, `mask`, `labels`, `table`).
pub fn output_name(op: &Op) -> &'static str {
    op.output().name()
}

/// `op`'s parameters as JSON fields (without the `op` tag).
fn fields(op: &Op) -> Map<String, Json> {
    match serde_json::to_value(op) {
        Ok(Json::Object(mut m)) => {
            m.remove("op");
            m
        }
        _ => Map::new(),
    }
}

/// `op`'s contract description, with `op`'s parameters as the defaults.
pub fn spec(op: &Op) -> OpSpec {
    let mut s = OpSpec::new(op_id(op), op.title()).family(op.family()).summary(op.description());
    for (ty, name) in op.inputs() {
        s = s.input(PortSpec::new(name, ty.name()));
    }
    s = s.output(PortSpec::new(output_name(op), op.output().name()));
    for (name, v) in fields(op) {
        let p = match &v {
            Json::Bool(b) => ParamSpec::switch(name, *b),
            Json::Number(n) if n.is_u64() || n.is_i64() => ParamSpec::integer(name, n.as_i64().unwrap_or(0)),
            Json::Number(n) => ParamSpec::number(name, n.as_f64().unwrap_or(0.0)),
            Json::String(t) => ParamSpec::text(name, t.clone()),
            _ => continue,
        };
        s = s.param(p);
    }
    // The margin at the default parameters (what the catalog shows); a run works out its own
    s = s.margin(kitchen_engine::Context::around(op.halo(), 2));
    if op.output() == crate::ops::PortType::Labels {
        // Objects cut by tile borders are joined after the walk (lucem-formats' Slide)
        s = s.finish(format!("{NAMESPACE}:stitch_labels"));
    }
    s
}

/// The op a node runs: its tag and parameters, checked.
pub fn op_of(op_id: &str, params: &BTreeMap<String, ParamValue>) -> Result<Op, String> {
    let template = op_for_id(op_id).ok_or_else(|| format!("{op_id} is not a lucem op"))?;
    let mut m = Map::new();
    m.insert("op".into(), Json::String(template.tag().into()));
    for (name, value) in params {
        m.insert(name.clone(), value.to_json());
    }
    // Integers given as numbers (a slider) are whole again: the op's fields say which
    for (name, default) in fields(&template) {
        if let (Some(Json::Number(given)), Json::Number(d)) = (m.get(&name).cloned(), default) {
            if (d.is_u64() || d.is_i64()) && !(given.is_u64() || given.is_i64()) {
                let v = given.as_f64().unwrap_or(0.0).round().max(0.0) as u64;
                m.insert(name, Json::from(v));
            }
        }
    }
    let op: Op = serde_json::from_value(Json::Object(m)).map_err(|e| format!("{op_id}: {e}"))?;
    op.validate()?;
    Ok(op)
}

/// A lucem [`Op`] as a kitchen-engine [`Operation`].
pub struct LucemOp {
    spec: OpSpec,
}

impl LucemOp {
    /// The operation for `op`'s kind (its parameters come from each node).
    pub fn new(op: &Op) -> Self {
        Self { spec: spec(op) }
    }
}

impl<D: ImageDomain> Operation<D> for LucemOp {
    fn spec(&self) -> &OpSpec {
        &self.spec
    }

    fn run(&self, mut call: Call<'_, D>) -> Result<BTreeMap<String, Value>, String> {
        let op = op_of(&self.spec.id, call.params)?.at_downsample(call.domain.downsample());
        let mut inputs = Vec::new();
        for (_, name) in op.inputs() {
            inputs.push(call.take(name)?);
        }
        let out = op.run(call.domain.client(), &inputs)?;
        Ok(BTreeMap::from([(output_name(&op).to_string(), out)]))
    }
}

/// Every lucem op, as the catalog lists them.
pub fn specs() -> Vec<OpSpec> {
    catalog().iter().map(spec).collect()
}

/// An engine for `domain` with every lucem op.
pub fn engine<D: ImageDomain + 'static>(domain: &D) -> Engine<D> {
    let mut e = Engine::new(domain);
    for op in catalog() {
        e.add(LucemOp::new(&op)).expect("lucem's own ops describe themselves correctly");
    }
    e
}

/// The context a pipeline needs around a pixel, in pixels of a level `downsample` level-0 pixels
/// apart: along each path to an output, the ops' halos (at their parameters, at that level) added
/// up; the most of any path.
pub fn halo<D: Domain>(engine: &Engine<D>, graph: &Graph, downsample: f64) -> kitchen_engine::Result<usize> {
    let plan = engine.check(graph)?;
    let mut at: BTreeMap<String, usize> = BTreeMap::new();
    // A source has no port and no halo before it
    let upstream = |at: &BTreeMap<String, usize>, e: &Endpoint| {
        if e.port.is_some() { at.get(&e.node).copied().unwrap_or(0) } else { 0 }
    };
    for id in &plan.order {
        let before = plan.inputs.get(id).map(|i| i.values().map(|e| upstream(&at, e)).max().unwrap_or(0)).unwrap_or(0);
        let own = match op_of(&plan.ops[id], &plan.params[id]) {
            Ok(op) => op.at_downsample(downsample).halo(),
            Err(_) => 0, // not a lucem op (a script): its contract margin is the engine's
        };
        at.insert(id.clone(), before + own);
    }
    for (id, forward) in &plan.forwards {
        let h = forward.values().map(|e| upstream(&at, e)).max().unwrap_or(0);
        at.insert(id.clone(), h);
    }
    Ok(plan.outputs.values().map(|e| upstream(&at, e)).max().unwrap_or(0))
}

/// Runs `graph` over `domain` (writing its outputs), with the context its ops need.
pub fn run<D: ImageDomain>(
    engine: &Engine<D>,
    graph: &Graph,
    domain: &mut D,
    cancel: &Cancel,
    progress: &mut dyn FnMut(&Progress),
) -> kitchen_engine::Result<RunReport> {
    let h = halo(engine, graph, domain.downsample())?;
    domain.set_halo(h);
    engine.run(graph, domain, cancel, progress)
}

/// The outputs of `graph` on one `piece` (the part on screen), trimmed, not written: lucem's
/// preview (hard case C). Make the piece with the context [`halo`] gives (lucem-formats'
/// `Slide::piece_for`).
pub fn preview<D: ImageDomain>(
    engine: &Engine<D>,
    graph: &Graph,
    domain: &D,
    piece: &Piece,
) -> kitchen_engine::Result<BTreeMap<String, Value>> {
    engine.preview(graph, domain, piece)
}

/// How an older spec ran: what the contract keeps out of a pipeline (decision 0015, 4 and 9).
#[derive(Debug, Clone, PartialEq)]
pub struct SpecSettings {
    /// Source name → the channel it read.
    pub channels: BTreeMap<String, usize>,
    /// The pyramid level it ran at.
    pub level: usize,
    /// Channels mapped from their range to 0–1.
    pub normalize: bool,
}

/// An older `PipelineSpec` as a contract pipeline (sources typed `image`, `lucem:<tag>` nodes, one
/// output named after its target) and its run settings.
pub fn from_spec(spec: &PipelineSpec) -> Result<(Graph, SpecSettings), EngineError> {
    spec.validate().map_err(EngineError::Parse)?;
    let mut g = Graph::new(APP);
    for name in spec.sources.keys() {
        g.sources.insert(name.clone(), crate::ops::PortType::Image.contract());
    }
    let endpoint = |id: &str| -> Endpoint {
        match spec.nodes.get(id) {
            Some(n) => Endpoint::port(id, output_name(&n.op)),
            None => Endpoint::source(id),
        }
    };
    for (id, n) in &spec.nodes {
        let mut node = Node::new(op_id(&n.op));
        for (name, v) in fields(&n.op) {
            if let Some(p) = ParamValue::from_json(&v) {
                node = node.with(name, p);
            }
        }
        node.enabled = n.enabled;
        g.nodes.insert(id.clone(), node);
        for (input, (_, port)) in n.inputs.iter().zip(n.op.inputs()) {
            g.connect(endpoint(input), Endpoint::port(id.clone(), port));
        }
    }
    g.outputs.insert(spec.target.clone(), endpoint(&spec.target));
    Ok((g, SpecSettings { channels: spec.sources.clone(), level: spec.level, normalize: spec.normalize }))
}

/// A pipeline file's contents, whichever format it is in: the contract's, or an older
/// `PipelineSpec` converted (with the settings it held). There are no other users of the older
/// format, so nothing reads it back.
pub fn open_pipeline(text: &str) -> Result<(Graph, Option<SpecSettings>), EngineError> {
    match Graph::from_json(text) {
        Ok(g) => Ok((g, None)),
        Err(contract) => match serde_json::from_str::<PipelineSpec>(text) {
            Ok(spec) => from_spec(&spec).map(|(g, s)| (g, Some(s))),
            Err(_) => Err(EngineError::Parse(contract)),
        },
    }
}
