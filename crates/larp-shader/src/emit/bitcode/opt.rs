//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value, bitcasts through `select` of free
//!   bitcasts) give their operand, `i32` block-entry PHIs strictly carrying
//!   `f32` bitcasts are retyped to `f32`, monotone guarded-demand unwraps
//!   redundant `select` guards, and empty trampolines/dead diamonds collapse
//!   in [`Module::simplify_cfg`]. Float arithmetic is left alone: `x + 0.0`
//!   and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a comparison in either operand order, a register read as a float
//!   again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the canonical
//!   comparison and its opposite). The lowering branches on a lane's
//!   condition and then guards each instruction behind the branch with the
//!   same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`LICM`]: pure, non-trapping loop-invariant operations (and constant
//!   constant-buffer rows when enabled) hoist out of natural loops into a
//!   dominating preheader.
//! - [`BARRIERS`]: redundant adjacent and read-after-read `dx.op.barrier`
//!   calls within a block are dropped when no intervening write, read-breaking
//!   load, resource call, or wave op stands between them.
//! - [`HOIST`]: uniform `dx.op.createHandleFromHeap` handles, their
//!   `dx.op.annotateHandle`, and pure non-trapping index chains hoist out
//!   of loops or to the nearest common dominator of sibling branches so
//!   [`REUSE`] collapses them.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::{HashMap, HashSet};

mod guarded_facts;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};
use crate::emit::shader::{
    ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Pure loop-invariant code motion to dominating loop preheaders.
pub const LICM: u32 = 128;
/// Redundant adjacent and read-after-read `dx.op.barrier(mode)` elimination within a block.
pub const BARRIERS: u32 = 256;
/// Uniform heap handles and their pure, non-trapping index operands, moved to a
/// dominating loop preheader or common dominator so [`REUSE`] collapses them.
pub const HOIST: u32 = 512;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Native SM 6.2 16-bit float (`half`) lowering where the host supports it.
pub const NATIVE_F16: u32 = 1024;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | LICM | BARRIERS | HOIST;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | NATIVE_F16;

/// `LARP_LICM_CBUF`: which loop-invariant reads leave loops from blocks that run
/// conditionally (`Module::can_hoist`): 1 (the default) constant buffer rows at constant
/// indices, 2 also descriptor handles, 0 neither. Keyed by the shader cache.
fn licm_cbuf() -> u32 {
    static LEVEL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("LARP_LICM_CBUF")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1)
    })
}

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// Native SM 6.2 16-bit integer or half-float values (`half` or `i16`).
    pub native_16bit: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
pub(super) struct Tree {
    pub(super) order: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` if unreachable; `0` for entry).
    pub(super) idom: Vec<usize>,
}

/// Whether block `a` dominates block `b` in the dominator tree `idom`.
fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Preserves IEEE-754 NaN semantics for every float
/// predicate (ordered stays ordered, unordered stays unordered).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// Decodes IEEE-754 binary16 bits into `f32` (preserving Inf/NaN classification).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let e = 127 - 14 - shift;
            let m = (mant << (shift + 13)) & 0x7F_FFFF;
            sign | (e << 23) | m
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13) | u32::from(mant != 0)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// Memory domain for a pointer traced through GEP chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrRoot {
    /// Immutable constant global (`init.is_some()`).
    ConstGlobal(u32),
    /// Non-escaping thread-private global (`space == 0`, `init.is_none()`).
    PrivateGlobal(u32),
    /// Non-escaping thread-group shared global (`space == 3`, LDS).
    SharedGlobal(u32),
    /// Escaped global or non-global pointer.
    Unknown,
}

/// Constant canonical scalar-leaf vs dynamic GEP path from a [`PtrRoot`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PtrPath {
    /// Canonical in-bounds root-to-scalar-leaf path with its exact leaf type.
    Const(Ty, Vec<u64>),
    Dynamic,
}

/// Classification of `Effect::Writes` `dx.op.*` calls for barrier and LICM analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteKind {
    /// Stage output sinks (`storeOutput*`, `emitIndices`, etc.).
    OutputOnly,
    /// Resource buffer/texture stores and atomics.
    ResourceMemory,
    /// `dx.op.barrier`.
    Barrier,
    /// `dx.op.discard` or any unrecognised side-effecting call.
    All,
}

fn write_kind(f: &Func) -> WriteKind {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    if name == "barrier" {
        WriteKind::Barrier
    } else if name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(
            name,
            "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream"
        )
    {
        WriteKind::OutputOnly
    } else if name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange")
    {
        WriteKind::ResourceMemory
    } else {
        WriteKind::All
    }
}

/// Intra-block `dx.op.barrier` tracking for [`BARRIERS`].
#[derive(Default)]
struct BarrierState {
    /// Mode of the last barrier when no memory or lane op has run since it.
    adj: Option<u64>,
    rar: RarState,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    /// Saw `B_anchor(anchor_mode)` with `(anchor_mode & 9) == 9`.
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid(mid_mode)` at `kept[mid_pos]`.
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid -> [>=1 LDS load]` where
    /// `(mid_mode & 1) != 0` and `mid_mode` has no UAV fence bits, followed
    /// only by non-atomic UAV or stage-output stores; drops `B_mid` on `Term::Ret`.
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal(_) | PtrRoot::PrivateGlobal(_) => {}
            PtrRoot::SharedGlobal(_) => match &mut self.rar {
                RarState::AfterAnchor { saw_lds_load, .. }
                | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                RarState::TailBeforeRet { .. } | RarState::None => {}
            },
            PtrRoot::Unknown => self.rar = RarState::None,
        }
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }
}

/// A natural loop detected via the dominator tree.
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum HandleSig {
    Global(u32),
    Func(u32),
    Int(u32, u64),
    Const(u32),
    Inst(u32),
    Bin(u8, Ty, Box<HandleSig>, Box<HandleSig>),
    Cast(u8, Ty, Box<HandleSig>),
    Extract(Box<HandleSig>, u32),
    Call(u32, Vec<HandleSig>),
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | LICM | BARRIERS | HOIST) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and LICM
            // exposes hoisted pure values to REUSE/FOLD outside the loop.
            let mut licm_cheap: HashMap<usize, usize> = HashMap::new();
            for _ in 0..6 {
                let mut changed = false;
                if passes & HOIST != 0 {
                    changed |= self.hoist_handles();
                }
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | BARRIERS) != 0 {
                    changed |= self.merge(passes);
                }
                if passes & FOLD != 0 {
                    changed |= self.retype_float_phis();
                    changed |= self.simplify_guarded_uses();
                    changed |= self.prune();
                    let reached = if passes & DEAD != 0 {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        Some(self.drop_dead_insts())
                    } else {
                        None
                    };
                    changed |= self.simplify_cfg(reached);
                }
                if passes & LICM != 0 {
                    changed |= self.licm(&mut licm_cheap);
                }
                if !changed {
                    break;
                }
            }
            if passes & FOLD != 0 && super::reuse::first_lanes(self) {
                self.merge(passes);
            }
            if passes & REUSE != 0 && super::reuse::descriptors(self) {
                self.merge(passes);
            }
            if passes & LOADS != 0 && passes & DEAD != 0 {
                super::reuse::raw_loads(self);
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & BARRIERS != 0 {
            self.dedup_barriers();
        }
    }

    fn barrier_mode(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.barrier"
            && let Some(&mode) = args.get(1)
            && let Some((_, bits)) = self.int_k(mode)
        {
            return Some(bits as u32);
        }
        None
    }

    /// Drops redundant back-to-back `dx.op.barrier` calls within a block when no
    /// memory read or write stands between them and one barrier's fence flags cover the other.
    fn dedup_barriers(&mut self) {
        let effects = self.effects();
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u32)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Some(mode) = self.barrier_mode(inst_idx) {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..)
                        | Op::Store(..)
                        | Op::AtomicRmw(..)
                        | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            self.funcs[*f as usize].name == "dx.op.barrier"
                                || matches!(
                                    effects[*f as usize],
                                    Effect::Reads | Effect::Lanes | Effect::Writes
                                )
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            if changed {
                let mut k = 0;
                body.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
            self.blocks[b].body = body;
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    pub(super) fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(
        &self,
        repl: &[Option<V>],
        v: V,
        holds: bool,
        facts: &mut Facts,
        learned: &mut Learned,
        depth: u32,
    ) {
        let v = resolve(repl, v);
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, learned, depth - 1);
                self.learn(repl, b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, a, false, facts, learned, depth - 1);
                self.learn(repl, b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The comparison itself and its opposite, both canonicalised so
            // flipped operands (`b > a` vs `a < b`) hit the same entry.
            Op::Cmp(p, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        facts.compares.entry(key)
                    {
                        e.insert(val);
                        learned.compares.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types.get(ty.0 as usize)? {
            TypeDef::Int(bits) => Some(*bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = self.consts.get(i as usize)? else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// A sound unsigned `u32` upper bound on integer `v` (up to `depth` ops deep),
    /// returning `None` if unbounded.
    pub(crate) fn u32_max_bound(&self, v: V, depth: u8) -> Option<u32> {
        if let Some((bits, k)) = self.int_k(v) {
            return (bits > 0 && bits <= 32).then_some(k as u32);
        }
        let V::Inst(i) = v else { return None };
        let next = depth.checked_sub(1)?;
        let bits = self.int_bits(self.insts[i as usize].ty)?;
        if bits == 0 || bits > 32 {
            return None;
        }
        let ty_max = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) => {
                let xb = self.int_bits(self.type_of(*x))?;
                if xb == 0 || xb > 32 {
                    return None;
                }
                let x_max = if xb == 32 { u32::MAX } else { (1u32 << xb) - 1 };
                Some(self.u32_max_bound(*x, next).unwrap_or(x_max).min(ty_max))
            }
            Op::Cast(Cast::Trunc, x) => {
                Some(self.u32_max_bound(*x, next).map_or(ty_max, |b| b.min(ty_max)))
            }
            Op::Bin(Bin::And, a, b) => {
                match (self.u32_max_bound(*a, next), self.u32_max_bound(*b, next)) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                let union = ba | bb;
                let bound = if union == 0 {
                    0
                } else {
                    u32::MAX >> union.leading_zeros()
                };
                Some(bound.min(ty_max))
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, sh)) = self.int_k(*b) {
                    if sh >= u64::from(bits) {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba >> sh)
                } else {
                    self.u32_max_bound(*a, next)
                }
            }
            Op::Bin(Bin::URem, a, b) => {
                let rem_max = if let Some((_, k)) = self.int_k(*b) {
                    u32::try_from(k).ok().and_then(|v| v.checked_sub(1))
                } else {
                    self.u32_max_bound(*b, next).and_then(|bb| bb.checked_sub(1))
                };
                match (self.u32_max_bound(*a, next), rem_max) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                    (None, None) => None,
                }
            }
            Op::Bin(Bin::UDiv, a, b) => {
                if let Some((_, d)) = self.int_k(*b) {
                    if d == 0 {
                        return None;
                    }
                    let ba = self.u32_max_bound(*a, next).unwrap_or(ty_max);
                    Some(ba / (d as u32))
                } else {
                    self.u32_max_bound(*a, next)
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_add(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Mul, a, b) => {
                let ba = self.u32_max_bound(*a, next)?;
                let bb = self.u32_max_bound(*b, next)?;
                ba.checked_mul(bb).filter(|&s| s <= ty_max)
            }
            Op::Bin(Bin::Shl, a, b) => {
                let (_, sh) = self.int_k(*b)?;
                if sh >= u64::from(bits) {
                    return None;
                }
                let ba = self.u32_max_bound(*a, next)?;
                let shifted = u64::from(ba) << sh;
                (shifted <= u64::from(ty_max)).then_some(shifted as u32)
            }
            Op::Select(_, t, f) => {
                Some(self.u32_max_bound(*t, next)?.max(self.u32_max_bound(*f, next)?))
            }
            Op::Phi(inc) => {
                if inc.is_empty() {
                    return None;
                }
                let mut m = 0u32;
                for &(val, _) in inc {
                    m = m.max(self.u32_max_bound(val, next)?);
                }
                Some(m)
            }
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("threadIdInGroup") {
                    return Some(
                        if args
                            .get(1)
                            .and_then(|&c| self.int_k(c))
                            .is_some_and(|(_, k)| k == 2)
                        {
                            63
                        } else {
                            1023
                        },
                    );
                }
                if fname.starts_with("flattenedThreadIdInGroup") {
                    return Some(1023);
                }
                if fname == "waveGetLaneIndex" {
                    return Some(127);
                }
                if fname.starts_with("binary.") && args.len() == 3 {
                    match self.int_k(args[0]) {
                        Some((_, 40)) => {
                            return match (
                                self.u32_max_bound(args[1], next),
                                self.u32_max_bound(args[2], next),
                            ) {
                                (Some(x), Some(y)) => Some(x.min(y)),
                                (Some(x), None) | (None, Some(x)) => Some(x.min(ty_max)),
                                (None, None) => None,
                            };
                        }
                        Some((_, 39)) => {
                            return Some(
                                self.u32_max_bound(args[1], next)?
                                    .max(self.u32_max_bound(args[2], next)?),
                            );
                        }
                        _ => {}
                    }
                }
                if fname.starts_with("tertiary.")
                    && args.len() == 4
                    && self.int_k(args[0]).is_some_and(|(_, op)| op == 52)
                {
                    let width_bound = self.u32_max_bound(args[1], next).map(|wb| {
                        if wb >= 32 {
                            u32::MAX
                        } else {
                            (1u32 << wb) - 1
                        }
                    });
                    let val_bound = self.u32_max_bound(args[3], next).map(|vb| {
                        if let Some((_, ok)) = self.int_k(args[2])
                            && ok < 32
                        {
                            vb >> ok
                        } else {
                            vb
                        }
                    });
                    return match (width_bound, val_bound) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                }
                None
            }
            _ => None,
        }
    }

    /// Number of guaranteed trailing zero bits on integer `v` (up to `depth` ops deep).
    pub(crate) fn even_low_bits(&self, v: V, depth: u8) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if k == 0 {
                bits.min(32)
            } else {
                k.trailing_zeros().min(bits).min(32)
            };
        }
        let V::Inst(i) = v else { return 0 };
        let Some(next) = depth.checked_sub(1) else {
            return 0;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b) => {
                self.even_low_bits(*a, next).min(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::And, a, b) => {
                self.even_low_bits(*a, next).max(self.even_low_bits(*b, next))
            }
            Op::Bin(Bin::Mul, a, b) => {
                (self.even_low_bits(*a, next) + self.even_low_bits(*b, next)).min(32)
            }
            Op::Bin(Bin::Shl, a, b) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    (self.even_low_bits(*a, next) + sh as u32).min(32)
                } else {
                    self.even_low_bits(*a, next)
                }
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, sh)) = self.int_k(*b)
                    && sh < 32
                {
                    self.even_low_bits(*a, next).saturating_sub(sh as u32)
                } else {
                    0
                }
            }
            Op::Select(_, t, f) => {
                self.even_low_bits(*t, next).min(self.even_low_bits(*f, next))
            }
            Op::Phi(inc) => inc
                .iter()
                .map(|&(val, _)| self.even_low_bits(val, next))
                .min()
                .unwrap_or(0),
            Op::Cast(Cast::ZExt | Cast::SExt, x) => self.even_low_bits(*x, next),
            Op::Call(f, args) => {
                let fname = self.funcs[*f as usize].name.as_str();
                let fname = fname.strip_prefix("dx.op.").unwrap_or(fname);
                if fname.starts_with("binary.")
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, op)| (37..=40).contains(&op))
                {
                    self.even_low_bits(args[1], next)
                        .min(self.even_low_bits(args[2], next))
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (x, y) = match (&self.consts[x as usize].1, &self.consts[y as usize].1) {
                    (Const::Float(x), Const::Float(y)) => (f32::from_bits(*x), f32::from_bits(*y)),
                    (Const::Half(x), Const::Half(y)) => (f16_to_f32(*x), f16_to_f32(*y)),
                    _ => return None,
                };
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        if let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && let Some(a2) = self.free_bitcast(a, from, ty)
                            && let Some(b2) = self.free_bitcast(b, from, ty)
                        {
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args) => {
                let (is_bin, is_tert) = {
                    let name = self.funcs[f as usize].name.as_str();
                    (
                        name == "dx.op.binary.i32" && args.len() == 3,
                        name == "dx.op.tertiary.i32" && args.len() == 4,
                    )
                };
                if is_bin {
                    let (op_v, a, b) = (args[0], args[1], args[2]);
                    let (_, op) = self.int_k(op_v)?;
                    if !matches!(op, 37..=40) {
                        return None;
                    }
                    if a == b {
                        return Some(a);
                    }
                    let (ka, kb) = (
                        self.int_k(a).map(|k| k.1 as u32),
                        self.int_k(b).map(|k| k.1 as u32),
                    );
                    if let (Some(x), Some(y)) = (ka, kb) {
                        let r = match op {
                            37 => (x as i32).max(y as i32) as u32,
                            38 => (x as i32).min(y as i32) as u32,
                            39 => x.max(y),
                            _ => x.min(y),
                        };
                        return Some(self.i32(r));
                    }
                    let (abs, dyn_v) = match (ka, kb) {
                        (Some(k), None) => (k, b),
                        (None, Some(k)) => (k, a),
                        _ => return None,
                    };
                    let smin = i32::MIN as u32;
                    let smax = i32::MAX as u32;
                    match (op, abs) {
                        (37, k) if k == smax => Some(self.i32(smax)),
                        (37, k) if k == smin => Some(dyn_v),
                        (38, k) if k == smin => Some(self.i32(smin)),
                        (38, k) if k == smax => Some(dyn_v),
                        (39, u32::MAX) => Some(self.i32(u32::MAX)),
                        (39, 0) => Some(dyn_v),
                        (40, 0) => Some(self.i32(0)),
                        (40, u32::MAX) => Some(dyn_v),
                        _ => None,
                    }
                } else if is_tert {
                    let (op_v, w, off, val) = (args[0], args[1], args[2], args[3]);
                    let (_, op) = self.int_k(op_v)?;
                    if !matches!(op, 51 | 52) {
                        return None;
                    }
                    let (kw, ko, kv) = (
                        self.int_k(w).map(|k| k.1 as u32),
                        self.int_k(off).map(|k| k.1 as u32),
                        self.int_k(val).map(|k| k.1 as u32),
                    );
                    if kw == Some(0) {
                        return Some(self.i32(0));
                    }
                    if let (Some(wk), Some(ok), Some(v)) = (kw, ko, kv)
                        && ok < 32
                        && wk <= 32 - ok
                    {
                        let r = if wk == 32 {
                            v
                        } else if op == 51 {
                            (((v << (32 - wk - ok)) as i32) >> (32 - wk)) as u32
                        } else {
                            (v << (32 - wk - ok)) >> (32 - wk)
                        };
                        return Some(self.i32(r));
                    }
                    None
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Whether `ty` is an indivisible scalar leaf (never a struct/array aggregate).
    fn is_scalar_ty(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
        )
    }

    /// Traces pointer `v` through arbitrarily deep GEP chains to its root
    /// global and canonical, provably in-bounds, non-overlapping scalar-leaf
    /// path (or [`PtrPath::Dynamic`] for any dynamic, out-of-bounds, negative,
    /// aggregate, or non-canonical pointer).
    fn trace_ptr(&self, mut v: V, escaped: &[bool]) -> (PtrRoot, PtrPath) {
        let mut hops: Vec<(Ty, Ty, Vec<V>)> = Vec::new();
        for _ in 0..=self.insts.len() {
            match v {
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    let root = if global.init.is_some() {
                        PtrRoot::ConstGlobal(g)
                    } else if escaped.get(g as usize).copied().unwrap_or(true) {
                        PtrRoot::Unknown
                    } else if global.space == 0 {
                        PtrRoot::PrivateGlobal(g)
                    } else if global.space == 3 {
                        PtrRoot::SharedGlobal(g)
                    } else {
                        PtrRoot::Unknown
                    };
                    let mut cur_ty = global.ty;
                    let g_space = global.space;
                    let mut path: Vec<u64> = Vec::new();
                    let mut parent_array_len: Option<u32> = None;
                    for (gep_ty, res_ty, idx) in hops.into_iter().rev() {
                        if gep_ty != cur_ty || idx.is_empty() {
                            return (root, PtrPath::Dynamic);
                        }
                        let mut consts = Vec::with_capacity(idx.len());
                        for ix in idx {
                            let Some((bits, k)) = self.int_k(ix) else {
                                return (root, PtrPath::Dynamic);
                            };
                            if bits == 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            consts.push(signed(bits, k));
                        }
                        let s0 = consts[0];
                        if s0 != 0 {
                            let (Some(len), Some(last)) = (parent_array_len, path.last_mut())
                            else {
                                return (root, PtrPath::Dynamic);
                            };
                            let next = i128::from(*last) + i128::from(s0);
                            if next < 0 || next >= i128::from(len) {
                                return (root, PtrPath::Dynamic);
                            }
                            *last = next as u64;
                        }
                        for &s in &consts[1..] {
                            if s < 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            match &self.types[cur_ty.0 as usize] {
                                TypeDef::Array(len, elem) if (s as u64) < u64::from(*len) => {
                                    path.push(s as u64);
                                    parent_array_len = Some(*len);
                                    cur_ty = *elem;
                                }
                                TypeDef::Struct(_, fields) if (s as u64) < fields.len() as u64 => {
                                    path.push(s as u64);
                                    parent_array_len = None;
                                    cur_ty = fields[s as usize];
                                }
                                _ => return (root, PtrPath::Dynamic),
                            }
                        }
                        if !matches!(
                            self.types[res_ty.0 as usize],
                            TypeDef::Ptr(pt, sp) if pt == cur_ty && sp == g_space
                        ) {
                            return (root, PtrPath::Dynamic);
                        }
                    }
                    if !self.is_scalar_ty(cur_ty) {
                        return (root, PtrPath::Dynamic);
                    }
                    return (root, PtrPath::Const(cur_ty, path));
                }
                V::Inst(id) => {
                    let inst = &self.insts[id as usize];
                    let Op::Gep(gep_ty, base, idx) = &inst.op else {
                        return (PtrRoot::Unknown, PtrPath::Dynamic);
                    };
                    hops.push((*gep_ty, inst.ty, idx.clone()));
                    v = *base;
                }
                _ => return (PtrRoot::Unknown, PtrPath::Dynamic),
            }
        }
        (PtrRoot::Unknown, PtrPath::Dynamic)
    }

    /// Per global: whether its address (or any GEP derived from it) escapes
    /// beyond direct `Gep`/`Load`/`Store`/`AtomicRmw`/`CmpXchg` pointer slots.
    fn escaped_globals(&self, order: &[usize]) -> Vec<bool> {
        let mut escaped = vec![false; self.globals.len()];
        if escaped.is_empty() {
            return escaped;
        }
        let mut gep_root: Vec<Option<u32>> = vec![None; self.insts.len()];
        let root_of = |gep_root: &[Option<u32>], v: V| match v {
            V::Global(g) => Some(g),
            V::Inst(i) => gep_root[i as usize],
            _ => None,
        };
        for &b in order {
            for &i in &self.blocks[b].body {
                if let Op::Gep(_, base, _) = self.insts[i as usize].op {
                    gep_root[i as usize] = root_of(&gep_root, base);
                }
            }
        }
        let mark = |escaped: &mut [bool], gep_root: &[Option<u32>], v: V| {
            if let Some(g) = root_of(gep_root, v) {
                escaped[g as usize] = true;
            }
        };
        for &b in order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::Gep(_, _, idx) => {
                        for &ix in idx {
                            mark(&mut escaped, &gep_root, ix);
                        }
                    }
                    Op::Load(_) => {}
                    Op::Store(_, val) | Op::AtomicRmw(_, _, val) => {
                        mark(&mut escaped, &gep_root, *val);
                    }
                    Op::CmpXchg(_, exp, new) => {
                        mark(&mut escaped, &gep_root, *exp);
                        mark(&mut escaped, &gep_root, *new);
                    }
                    other => {
                        for_each_operand(other, |v| mark(&mut escaped, &gep_root, v));
                    }
                }
            }
        }
        escaped
    }

    /// Whether `p` is a provably in-bounds constant pointer to a scalar of
    /// type `val_ty` inside an immutable constant global (safe to load
    /// speculatively during LICM).
    fn is_in_bounds_const_global_ptr(&self, p: V, val_ty: Ty) -> bool {
        matches!(
            self.trace_ptr(p, &[]),
            (PtrRoot::ConstGlobal(_), PtrPath::Const(leaf_ty, _)) if leaf_ty == val_ty
        )
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types.get(to.0 as usize)?, TypeDef::Float);
        let to_half = matches!(self.types.get(to.0 as usize)?, TypeDef::Half);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                Some(self.f16(bits as u16))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Half(bits) if self.int_bits(to) == Some(16) => Some(self.i16(bits)),
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored (walk
                // arbitrarily deep GEP chains).
                let mut cur = *p;
                for _ in 0..=self.insts.len() {
                    match cur {
                        V::Global(g) if self.globals[g as usize].init.is_some() => {
                            return Effect::Pure;
                        }
                        V::Inst(g) => match &self.insts[g as usize].op {
                            Op::Gep(_, base, _) => cur = *base,
                            _ => break,
                        },
                        _ => break,
                    }
                }
                Effect::Reads
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether instruction `i` is a pure operation whose value is the same
    /// wherever it runs, and which does not trap on a value a branch excluded.
    /// [`HOIST`] moves the instructions a handle's index is made from above the
    /// branches that make it, so they run on paths which never reached them.
    fn hoistable_index(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _) => false,
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount) => self
                .int_k(*amount)
                .zip(self.int_bits(self.insts[i as usize].ty))
                .is_some_and(|((_, k), bits)| k < u64::from(bits)),
            Op::Bin(..) | Op::Cast(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                match name {
                    // Only speculate `cbufferLoadLegacy*` when its row index is a constant.
                    name if name.starts_with("cbufferLoadLegacy") => {
                        args.get(2).is_some_and(|&ix| self.int_k(ix).is_some())
                    }
                    name if name.starts_with("createHandleForLib")
                        || name == "createHandleFromBinding" =>
                    {
                        true
                    }
                    // `dx.op.binary.i32`: only `IMax`/`IMin`/`UMax`/`UMin`
                    // (opcodes `37..=40`, used for heap index clamps).
                    "binary.i32" => args
                        .first()
                        .and_then(|&op| self.int_k(op))
                        .is_some_and(|(_, op)| matches!(op, 37..=40)),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn handle_sig(
        &self,
        v: V,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
    ) -> Option<HandleSig> {
        Some(match v {
            V::Global(g) => HandleSig::Global(g),
            V::Func(f) => HandleSig::Func(f),
            V::Const(c) => match self.int_k(v) {
                Some((bits, k)) => HandleSig::Int(bits, k),
                None => HandleSig::Const(c),
            },
            V::Inst(op) => {
                if rem_depth == 0 || !self.hoistable_index(op) {
                    return Some(HandleSig::Inst(op));
                }
                if let Some(cached) = &memo[op as usize] {
                    return Some(cached.clone());
                }
                let sig = self.inst_handle_sig(op, rem_depth - 1, memo)?;
                memo[op as usize] = Some(sig.clone());
                sig
            }
        })
    }

    fn inst_handle_sig(
        &self,
        i: u32,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
    ) -> Option<HandleSig> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let mut sa = self.handle_sig(*a, rem_depth, memo)?;
                let mut sb = self.handle_sig(*b, rem_depth, memo)?;
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                if commutes && sb < sa {
                    std::mem::swap(&mut sa, &mut sb);
                }
                HandleSig::Bin(*op as u8, inst.ty, Box::new(sa), Box::new(sb))
            }
            Op::Cast(op, a) => {
                let sa = self.handle_sig(*a, rem_depth, memo)?;
                HandleSig::Cast(*op as u8, inst.ty, Box::new(sa))
            }
            Op::Extract(a, n) => {
                let sa = self.handle_sig(*a, rem_depth, memo)?;
                HandleSig::Extract(Box::new(sa), *n)
            }
            Op::Call(f, args) => {
                let mut sargs = Vec::with_capacity(args.len());
                for &a in args {
                    sargs.push(self.handle_sig(a, rem_depth, memo)?);
                }
                HandleSig::Call(*f, sargs)
            }
            _ => return None,
        })
    }

    /// Maximum `depth[def_block]` across non-hoistable `V::Inst` leaves
    /// reachable from `v` through [`Self::hoistable_index`] chains.
    fn min_handle_depth(
        &self,
        v: V,
        rem_depth: u8,
        def_block: &[usize],
        depth: &[usize],
        memo: &mut [Option<Option<usize>>],
    ) -> Option<usize> {
        let V::Inst(op) = v else {
            return Some(0);
        };
        let b = def_block[op as usize];
        if b == usize::MAX {
            return None;
        }
        if rem_depth == 0 || !self.hoistable_index(op) {
            return Some(depth[b]);
        }
        if let Some(cached) = memo[op as usize] {
            return cached;
        }
        let mut need = Some(0usize);
        for_each_operand(&self.insts[op as usize].op, |child| {
            let Some(cur) = need else { return };
            match self.min_handle_depth(child, rem_depth - 1, def_block, depth, memo) {
                Some(d) => need = Some(cur.max(d)),
                None => need = None,
            }
        });
        memo[op as usize] = Some(need);
        need
    }

    /// [`HOIST`]: a uniform `dx.op.createHandleFromHeap`, its
    /// `dx.op.annotateHandle` and the pure, non-trapping instructions its index
    /// is made from move when profitable (out of natural loops or when identical
    /// across >= 2 blocks to their nearest common dominator).
    fn hoist_handles(&mut self) -> bool {
        let is_false = |m: &Self, v: V| m.int_k(v).is_some_and(|(_, k)| k == 0);
        let any_handle = self.blocks.iter().any(|b| {
            b.body.iter().any(|&i| {
                matches!(&self.insts[i as usize].op, Op::Call(f, args)
                    if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                        && args.len() >= 4
                        && is_false(self, args[3]))
            })
        });
        if !any_handle || self.blocks.len() <= 1 {
            return false;
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut depth = vec![0usize; n];
        let mut stack = vec![0usize];
        while let Some(b) = stack.pop() {
            for &c in &tree.children[b] {
                depth[c] = depth[b] + 1;
                stack.push(c);
            }
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut blocks = vec![false; n];
                        blocks[h] = true;
                        loops.push((h, blocks));
                        loops.len() - 1
                    }
                };
                let mut lstack = vec![b];
                while let Some(x) = lstack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        lstack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        let common = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };

        let mut handles: Vec<(u32, usize, HandleSig)> = Vec::new();
        let mut groups: HashMap<HandleSig, Vec<(u32, usize)>> = HashMap::new();
        let mut sig_memo: Vec<Option<HandleSig>> = vec![None; self.insts.len()];
        let mut uniform_memo: Vec<Option<bool>> = vec![None; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && args.len() >= 4
                    && is_false(self, args[3])
                    && super::uniformity::uniform(self, args[1], &mut uniform_memo, 16)
                    && let Some(sig) = self.inst_handle_sig(i, 16, &mut sig_memo)
                {
                    groups.entry(sig.clone()).or_default().push((i, b));
                    handles.push((i, b, sig));
                }
            }
        }
        if handles.is_empty() {
            return false;
        }

        let mut depth_memo: Vec<Option<Option<usize>>> = vec![None; self.insts.len()];
        let handle_min_depth = |h: u32, memo: &mut [Option<Option<usize>>]| -> Option<usize> {
            let mut need = Some(0usize);
            for_each_operand(&self.insts[h as usize].op, |child| {
                let Some(cur) = need else { return };
                match self.min_handle_depth(child, 16, &def_block, &depth, memo) {
                    Some(d) => need = Some(cur.max(d)),
                    None => need = None,
                }
            });
            need
        };

        let mut goals: Vec<Option<usize>> = vec![None; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let tighten = |goals: &mut [Option<usize>], inst: u32, cand: usize| -> bool {
            match goals[inst as usize] {
                Some(old) if depth[cand] >= depth[old] => false,
                _ => {
                    goals[inst as usize] = Some(cand);
                    true
                }
            }
        };

        // True iff every path leaving `from` hits some block in `targets` before
        // exiting the function OR entering a target-avoiding cycle (proving
        // hoisting to `from` is strictly non-speculative).
        let must_reach = |from: usize, targets: &[usize]| -> bool {
            // 0 = unvisited, 1 = on-stack, 2 = proven reaches `targets`
            let mut color = vec![0u8; n];
            fn dfs(
                blocks: &[super::Block],
                u: usize,
                targets: &[usize],
                color: &mut [u8],
            ) -> bool {
                if targets.contains(&u) || color[u] == 2 {
                    return true;
                }
                if color[u] == 1 {
                    return false; // target-avoiding cycle
                }
                color[u] = 1;
                let succs = successors(blocks[u].term);
                if succs.is_empty() {
                    return false;
                }
                for &s in succs.iter() {
                    if !dfs(blocks, s, targets, color) {
                        return false;
                    }
                }
                color[u] = 2;
                true
            }
            dfs(&self.blocks, from, targets, &mut color)
        };

        for (h, b, sig) in handles {
            let Some(min_d) = handle_min_depth(h, &mut depth_memo) else {
                continue;
            };
            let mut goal: Option<usize> = None;
            if let Some(group) = groups.get(&sig)
                && group.iter().any(|&(_, other)| other != b)
            {
                let mut lca = b;
                for &(_, other) in group {
                    lca = common(lca, other);
                }
                let target_blocks: Vec<usize> = group.iter().map(|&(_, blk)| blk).collect();
                if min_d <= depth[lca]
                    && lca != b
                    && depth[lca] < depth[b]
                    && must_reach(lca, &target_blocks)
                {
                    goal = Some(lca);
                }
            }
            for (header, in_loop) in &loops {
                if !in_loop[b] || *header == 0 {
                    continue;
                }
                let exit_dom = tree.idom[*header];
                if exit_dom != usize::MAX
                    && min_d <= depth[exit_dom]
                    && depth[exit_dom] < depth[b]
                    && goal.is_none_or(|g| depth[exit_dom] < depth[g])
                    && must_reach(exit_dom, &[b])
                {
                    goal = Some(exit_dom);
                }
            }
            if let Some(g) = goal
                && tighten(&mut goals, h, g)
            {
                work.push(h);
            }
        }
        if work.is_empty() {
            return false;
        }
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && let Some(g) = goals[h as usize]
                {
                    tighten(&mut goals, i, g);
                }
            }
        }
        while let Some(i) = work.pop() {
            let Some(g) = goals[i as usize] else { continue };
            for_each_operand(&self.insts[i as usize].op, |v| {
                let V::Inst(op) = v else { return };
                if def_block[op as usize] == usize::MAX || !self.hoistable_index(op) {
                    return;
                }
                if tighten(&mut goals, op, g) {
                    work.push(op);
                }
            });
        }
        let mut moved = false;
        for &b in &tree.order {
            if b == 0 {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                let Some(mut target) = goals[i as usize] else {
                    kept.push(i);
                    continue;
                };
                let mut ok = true;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    let V::Inst(op) = v else { return };
                    match def_block[op as usize] {
                        usize::MAX => ok = false,
                        ob if depth[ob] > depth[target] => target = ob,
                        _ => {}
                    }
                });
                if !ok
                    || target == b
                    || depth[target] >= depth[b]
                    || !dominates(&tree.idom, target, b)
                {
                    kept.push(i);
                    continue;
                }
                self.blocks[target].body.push(i);
                def_block[i as usize] = target;
                moved = true;
            }
            self.blocks[b].body = kept;
        }
        moved
    }

    fn is_ro_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => {
                let Some(&V::Const(props)) = args.get(2) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                    return false;
                };
                let Some(&kind_c) = fields.first() else {
                    return false;
                };
                if !matches!(
                    self.int_k(V::Const(kind_c)),
                    Some((32, k)) if (k & 0x7000) == 0 && (1..=13).contains(&(k & 0xff))
                ) {
                    return false;
                }
                if let Some(&V::Inst(inner)) = args.get(1)
                    && let Op::Call(inner_f, _) = &self.insts[inner as usize].op
                    && self.funcs[*inner_f as usize].name == "dx.op.createHandleFromBinding"
                {
                    return self.is_ro_handle(V::Inst(inner));
                }
                true
            }
            "dx.op.createHandleFromBinding" => {
                let Some(&V::Const(bind)) = args.get(1) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                    return false;
                };
                let Some(&class_c) = fields.get(3) else {
                    return false;
                };
                if !matches!(self.int_k(V::Const(class_c)), Some((_, 0 | 2))) {
                    return false;
                }
                let is_slot_memory = matches!(
                    (
                        fields.first().and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(1).and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(2).and_then(|&c| self.int_k(V::Const(c))),
                    ),
                    (Some((_, lo)), Some((_, hi)), Some((_, space)))
                        if space == u64::from(ROOT_CBV_SPACE)
                            && lo <= u64::from(SLOT_MEMORY)
                            && u64::from(SLOT_MEMORY) <= hi
                );
                !is_slot_memory
            }
            _ => false,
        }
    }

    pub(super) fn is_speculatable_pure_call(name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        matches!(
            base,
            "unary"
                | "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
                | "makeDouble"
                | "splitDouble"
                | "dot2AddHalf"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches_by_header.entry(s).or_default().push(b);
                }
            }
        }
        let n_blocks = self.blocks.len();
        let mut loops: Vec<NaturalLoop> = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            if header == 0 {
                continue;
            }
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop {
                header,
                in_loop,
                size,
            });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    fn can_hoist(
        &self,
        effects: &[Effect],
        i: u32,
        guaranteed: bool,
        loop_has_no_writes: bool,
    ) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::URem, _, rhs) => {
                self.int_k(*rhs).is_some_and(|(_, k)| k != 0)
            }
            Op::Bin(Bin::SDiv, _, rhs) => self
                .int_k(*rhs)
                .is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1),
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Load(p) => {
                self.class(effects, i) == Effect::Pure
                    && (guaranteed
                        || self.is_in_bounds_const_global_ptr(*p, self.insts[i as usize].ty))
            }
            Op::Call(f, args) => {
                if effects[*f as usize] == Effect::Reads {
                    if !(loop_has_no_writes && guaranteed) {
                        return false;
                    }
                    let name = self.funcs[*f as usize].name.as_str();
                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                    if name.starts_with("cbufferLoad") {
                        return true;
                    }
                    if name.starts_with("rawBufferLoad")
                        || name.starts_with("bufferLoad")
                        || name.starts_with("textureLoad")
                    {
                        return args.get(1).is_some_and(|&h| self.is_ro_handle(h));
                    }
                    return false;
                }
                if effects[*f as usize] != Effect::Pure {
                    return false;
                }
                if guaranteed {
                    return true;
                }
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if Self::is_speculatable_pure_call(name) {
                    return true;
                }
                (licm_cbuf() >= 1
                    && name.starts_with("cbufferLoadLegacy")
                    && args.get(2).is_some_and(|&ix| self.int_k(ix).is_some()))
                    || (licm_cbuf() >= 2
                        && matches!(
                            name,
                            "createHandleFromHeap" | "createHandleFromBinding" | "annotateHandle"
                        ))
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    fn operands_invariant(
        &self,
        i: u32,
        in_loop: &[bool],
        def_block: &[usize],
        idom: &[usize],
        dom_target: usize,
    ) -> bool {
        let mut ok = true;
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(op) = v {
                let b = def_block[op as usize];
                if b == usize::MAX || in_loop[b] || !dominates(idom, b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    fn split_preheader(
        &mut self,
        entry_pred: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur_idx: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        match self.blocks[entry_pred].term {
            Some(Term::CondBr(c, t, f)) => {
                let t = if t == header { ph } else { t };
                let f = if f == header { ph } else { f };
                self.blocks[entry_pred].term = Some(Term::CondBr(c, t, f));
            }
            _ => unreachable!("split_preheader called on non-CondBr predecessor"),
        }
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry_pred {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry_pred);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry_pred]);
        for p in &mut tree.preds[header] {
            if *p == entry_pred {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry_pred] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        for (k, lp) in loops.iter_mut().enumerate() {
            let in_outer = k != cur_idx && lp.in_loop[entry_pred] && lp.in_loop[header];
            lp.in_loop.push(in_outer);
            if in_outer {
                lp.size += 1;
            }
        }
        ph
    }

    /// [`LICM`]: hoists pure, non-trapping loop-invariant instructions out of
    /// natural loops (innermost first) to their dominating preheader.
    fn licm(&mut self, licm_cheap: &mut HashMap<usize, usize>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return false;
        }

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut any_changed = false;
        for idx in 0..loops.len() {
            let header = loops[idx].header;
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| !loops[idx].in_loop[p])
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let entry_pred = outside_preds[0];
            let mut preheader = match self.blocks[entry_pred].term {
                Some(Term::Br(t)) if t == header => Some(entry_pred),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };

            let mut guaranteed_blocks = vec![false; self.blocks.len()];
            let mut cur = header;
            loop {
                if guaranteed_blocks[cur] {
                    break;
                }
                guaranteed_blocks[cur] = true;
                let has_barrier_exit = self.blocks[cur].body.iter().any(|&inst_id| {
                    matches!(self.insts[inst_id as usize].op, Op::Call(f, _)
                        if effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All)
                });
                if has_barrier_exit {
                    break;
                }
                match self.blocks[cur].term {
                    Some(Term::Br(next))
                        if loops[idx].in_loop[next]
                            && next != header
                            && tree.preds[next].len() == 1
                            && tree.preds[next][0] == cur =>
                    {
                        cur = next;
                    }
                    _ => break,
                }
            }
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| loops[idx].in_loop[b])
                .collect();
            let loop_has_no_writes = !loop_blocks.iter().any(|&lb| {
                self.blocks[lb].body.iter().any(|&inst_id| {
                    match &self.insts[inst_id as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                        _ => false,
                    }
                })
            });

            const MAX_CHEAP_HOIST: usize = 32;
            let hoisted_cheap = licm_cheap.entry(header).or_insert(0);
            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let mut guaranteed = guaranteed_blocks[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if let Op::Call(f, _) = self.insts[i as usize].op
                            && effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All
                        {
                            guaranteed = false;
                        }
                        let dom_target = preheader.unwrap_or(entry_pred);
                        let is_expensive =
                            matches!(self.insts[i as usize].op, Op::Call(..) | Op::Load(..));
                        let under_budget = is_expensive || *hoisted_cheap < MAX_CHEAP_HOIST;
                        if under_budget
                            && self.can_hoist(&effects, i, guaranteed, loop_has_no_writes)
                            && self.operands_invariant(
                                i,
                                &loops[idx].in_loop,
                                &def_block,
                                &tree.idom,
                                dom_target,
                            )
                        {
                            if !is_expensive {
                                *hoisted_cheap += 1;
                            }
                            let ph = match preheader {
                                Some(ph) => ph,
                                None => {
                                    let ph = self.split_preheader(
                                        entry_pred,
                                        header,
                                        &mut tree,
                                        &mut loops,
                                        idx,
                                    );
                                    preheader = Some(ph);
                                    ph
                                }
                            };
                            self.blocks[ph].body.push(i);
                            def_block[i as usize] = ph;
                            round_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
        }
        any_changed
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic")
        })
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool) -> bool {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        if !(name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad")) {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, "dx.op.annotateHandle")?;
            let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                Key::Cmp(cp, ca, cb)
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => {
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, op)| matches!(op, 37..=40))
                    && args[2] < args[1]
                {
                    Key::Call(*f, vec![args[0], args[2], args[1]])
                } else {
                    Key::Call(*f, args.clone())
                }
            }
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let escaped = if passes & BARRIERS != 0 {
            self.escaped_globals(&tree.order)
        } else {
            Vec::new()
        };
        let fixed = (passes & FIXED != 0).then(|| !self.stores_to_buffers());
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(&repl, c, b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if passes & FACTS != 0
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed.is_some_and(|every| self.fixed_read(i, every)),
                    _ => false,
                };
                if unchanging && let Some(key) = self.key(i) {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    read.clear();
                }
                if passes & BARRIERS != 0 {
                    match &self.insts[i as usize].op {
                        Op::Load(p) => {
                            let (root, _) = self.trace_ptr(*p, &escaped);
                            barriers.on_load(root);
                        }
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => {
                            barriers.reset();
                        }
                        Op::Call(f, args) => match class {
                            Effect::Reads | Effect::Lanes => barriers.reset(),
                            Effect::Pure => {
                                if self.funcs[*f as usize].attr != Some(Attr::ReadNone) {
                                    barriers.reset();
                                }
                            }
                            Effect::Writes => match write_kind(&self.funcs[*f as usize]) {
                                WriteKind::Barrier => {
                                    let mode = if args.len() == 2
                                        && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                    {
                                        self.int_k(args[1]).map(|(_, m)| m)
                                    } else {
                                        None
                                    };
                                    if self.is_void(self.insts[i as usize].ty) {
                                        if let (Some(prev), Some(m)) = (barriers.adj, mode)
                                            && (prev & m) == m
                                        {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(m) = mode {
                                            let next_pos = kept.len();
                                            barriers.rar = match barriers.rar {
                                                RarState::AfterAnchor {
                                                    anchor_mode,
                                                    saw_lds_load: true,
                                                } if (m & 9) != 0 && (anchor_mode & m) == m => {
                                                    RarState::AfterMid {
                                                        anchor_mode,
                                                        mid_mode: m,
                                                        mid_pos: next_pos,
                                                        saw_lds_load: false,
                                                    }
                                                }
                                                RarState::AfterMid {
                                                    anchor_mode,
                                                    mid_mode,
                                                    mid_pos,
                                                    saw_lds_load: true,
                                                } => {
                                                    if (m & 9) == 9
                                                        && (m & mid_mode) == mid_mode
                                                    {
                                                        kept[mid_pos] = u32::MAX;
                                                        dropped_kept = true;
                                                        changed = true;
                                                        if (anchor_mode & m) == m {
                                                            RarState::AfterMid {
                                                                anchor_mode,
                                                                mid_mode: m,
                                                                mid_pos: next_pos,
                                                                saw_lds_load: false,
                                                            }
                                                        } else {
                                                            RarState::AfterAnchor {
                                                                anchor_mode: m,
                                                                saw_lds_load: false,
                                                            }
                                                        }
                                                    } else if (mid_mode & 9) == 9
                                                        && (m & 9) != 0
                                                        && (mid_mode & m) == m
                                                    {
                                                        RarState::AfterMid {
                                                            anchor_mode: mid_mode,
                                                            mid_mode: m,
                                                            mid_pos: next_pos,
                                                            saw_lds_load: false,
                                                        }
                                                    } else if (m & 9) == 9 {
                                                        RarState::AfterAnchor {
                                                            anchor_mode: m,
                                                            saw_lds_load: false,
                                                        }
                                                    } else {
                                                        RarState::None
                                                    }
                                                }
                                                _ if (m & 9) == 9 => RarState::AfterAnchor {
                                                    anchor_mode: m,
                                                    saw_lds_load: false,
                                                },
                                                _ => RarState::None,
                                            };
                                            barriers.adj = Some(m);
                                        } else {
                                            barriers.reset();
                                        }
                                    } else {
                                        barriers.reset();
                                    }
                                }
                                WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                WriteKind::ResourceMemory => {
                                    let name = self.funcs[*f as usize].name.as_str();
                                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                                    if name.starts_with("atomic") {
                                        barriers.reset();
                                    } else {
                                        barriers.on_non_lds_sink_store();
                                    }
                                }
                                WriteKind::All => barriers.reset(),
                            },
                        },
                        _ => {}
                    }
                }
                kept.push(i);
            }
            if passes & BARRIERS != 0 && matches!(self.blocks[b].term, Some(Term::Ret)) {
                match barriers.rar {
                    RarState::AfterMid {
                        mid_mode,
                        mid_pos,
                        saw_lds_load: true,
                        ..
                    } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                        kept[mid_pos] = u32::MAX;
                        dropped_kept = true;
                        changed = true;
                    }
                    RarState::TailBeforeRet { mid_pos } => {
                        kept[mid_pos] = u32::MAX;
                        dropped_kept = true;
                        changed = true;
                    }
                    _ => {}
                }
            }
            if dropped_kept {
                kept.retain(|&id| id != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// [`FOLD`]: retypes `i32` block-entry PHIs that strictly carry float bit
    /// patterns (incoming `bitcast f32 -> i32`, `i32` constants other than sNaN,
    /// `undef`, or peer candidate PHIs) and whose every use is
    /// `bitcast i32 -> f32` (or a peer candidate PHI) directly to `f32`,
    /// eliminating redundant loop-edge bitcasts.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let mut candidates: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    candidates.insert(p);
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }

        let mut non_phi_users: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut phi_consumers: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut bad_phi_term: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && candidates.contains(&src)
                        {
                            phi_consumers.entry(src).or_default().push(p);
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && candidates.contains(&src)
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term
                && candidates.contains(&src)
            {
                bad_phi_term.insert(src);
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        candidates.retain(|&p| {
            !bad_phi_term.contains(&p)
                && non_phi_users
                    .get(&p)
                    .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)))
        });

        let prune = |candidates: &mut HashSet<u32>| loop {
            let before = candidates.len();
            let snap = candidates.clone();
            candidates.retain(|&p| {
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|q| snap.contains(q)));
                if !consumers_ok {
                    return false;
                }
                let Op::Phi(inc) = &self.insts[p as usize].op else {
                    return false;
                };
                inc.iter().all(|&(v, _)| match v {
                    V::Inst(src) => snap.contains(&src) || is_bitcast_f32_to_i32(self, v).is_some(),
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => {
                            let b32 = bits as u32;
                            !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                        }
                        Const::Undef => true,
                        _ => false,
                    },
                    _ => false,
                })
            });
            if candidates.len() == before {
                break;
            }
        };
        prune(&mut candidates);

        let mut reaches_bitcast: HashSet<u32> = candidates
            .iter()
            .copied()
            .filter(|p| !non_phi_users.get(p).is_none_or(Vec::is_empty))
            .collect();
        loop {
            let before = reaches_bitcast.len();
            for &p in &candidates {
                if !reaches_bitcast.contains(&p)
                    && phi_consumers
                        .get(&p)
                        .is_some_and(|qs| qs.iter().any(|q| reaches_bitcast.contains(q)))
                {
                    reaches_bitcast.insert(p);
                }
            }
            if reaches_bitcast.len() == before {
                break;
            }
        }
        candidates.retain(|p| reaches_bitcast.contains(p));
        prune(&mut candidates);
        if candidates.is_empty() {
            return false;
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &p in &candidates {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(candidates.len());
        let mut cand_list: Vec<u32> = candidates.iter().copied().collect();
        cand_list.sort_unstable();
        for p in cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if candidates.contains(&src) => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        self.simplify_cfg_inner(reached).0
    }

    fn simplify_cfg_inner(&mut self, reached: Option<Vec<bool>>) -> (bool, usize) {
        let n = self.blocks.len();
        if n <= 1 {
            return (false, 0);
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;
        let mut rounds = 0usize;

        loop {
            rounds += 1;
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert!(
                                !self.blocks[b].body.contains(&id),
                                "coalesced block {b} phi references instruction {id} in its own body"
                            );
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)` with
            //    phi-free `t != 0`): `CondBr` threading preserves critical-edge
            //    splitters (dedicated exits and preheaders), while `Br` threading
            //    may point multiple predecessors at a phi-free target (repaired by
            //    `single_latches()` before `write()`):
            //    - Fold dead diamonds (`CondBr(_, a, b)` where both arms reach the
            //      same phi-free target `t`) -> `Br(t)`.
            //    - Thread `Br(dst)` -> `Br(t)`.
            //    - Thread a `CondBr` arm only when it holds the unique entry chain
            //      to a single-predecessor `t`.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize,
                                     target: usize,
                                     pred_count: &[usize],
                                     thread_next: &[Option<usize>]|
             -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            // Phase 3A: rewrite non-trampoline predecessors first so trampolines keep
            // stable terminators until Phase 3B reaps dead ones. Also propagate any
            // newly-folded empty phi-free dead diamonds backward via a predecessor
            // worklist so nested dead diamonds collapse in O(N) total visits.
            let mut preds: Vec<Vec<usize>> = Vec::new();
            let mut diamond_wl: Vec<usize> = Vec::new();
            let newly_trampolined = |p: usize,
                                         ta: usize,
                                         blocks: &[super::Block],
                                         reached: &[bool],
                                         thread_next: &mut [Option<usize>],
                                         dest: &mut [usize],
                                         preds: &mut Vec<Vec<usize>>,
                                         diamond_wl: &mut Vec<usize>| {
                if p != 0
                    && ta != 0
                    && ta != p
                    && blocks[p].phis.is_empty()
                    && blocks[p].body.is_empty()
                    && blocks[ta].phis.is_empty()
                    && thread_next[p].is_none()
                {
                    let final_t = dest[ta];
                    thread_next[p] = Some(ta);
                    dest[p] = final_t;
                    if preds.is_empty() {
                        preds.resize_with(n, Vec::new);
                        for (src, blk) in blocks.iter().enumerate() {
                            if !reached[src] {
                                continue;
                            }
                            let succs = successors(blk.term);
                            for (idx, &s) in succs.iter().enumerate() {
                                if !succs[..idx].contains(&s) {
                                    preds[s].push(src);
                                }
                            }
                        }
                    }
                    diamond_wl.extend(preds[p].iter().copied());
                }
            };
            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                            newly_trampolined(
                                p,
                                ta,
                                &self.blocks,
                                &reached,
                                &mut thread_next,
                                &mut dest,
                                &mut preds,
                                &mut diamond_wl,
                            );
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count, &thread_next) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count, &thread_next) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            while let Some(q) = diamond_wl.pop() {
                if !reached[q] {
                    continue;
                }
                if thread_next[q].is_some() {
                    // Propagate redirected destinations through empty unconditional
                    // splitters/trampolines (`Ci -> Ti -> C(i+1)`) so splitter-connected
                    // nested diamonds collapse in the same round.
                    if let Some(Term::Br(dst)) = self.blocks[q].term {
                        let new_dest = dest[dst];
                        if new_dest != dest[q] && new_dest != q {
                            dest[q] = new_dest;
                            if !preds.is_empty() {
                                diamond_wl.extend(preds[q].iter().copied());
                            }
                        }
                    }
                    continue;
                }
                match self.blocks[q].term {
                    Some(Term::CondBr(_, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[q].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                            newly_trampolined(
                                q,
                                ta,
                                &self.blocks,
                                &reached,
                                &mut thread_next,
                                &mut dest,
                                &mut preds,
                                &mut diamond_wl,
                            );
                        }
                    }
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            newly_trampolined(
                                q,
                                ta,
                                &self.blocks,
                                &reached,
                                &mut thread_next,
                                &mut dest,
                                &mut preds,
                                &mut diamond_wl,
                            );
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            // Phase 3B: reap dead trampolines using live terminators.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // Phase 3C: shorten any surviving trampoline chains (critical-edge splitters).
            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // Phase 3D: reap interior trampolines orphaned by Phase 3C.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        (any_changed, rounds)
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Removes dead instructions and phis from reachable blocks and empties
    /// unreachable blocks (leaving function/table cleanup to [`Self::drop_dead`]).
    fn drop_dead_insts(&mut self) -> Vec<bool> {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let native16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= native16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let ot = self.type_of(v);
                    u.int64 |= wide(ot);
                    u.native_16bit |= native16(ot);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_half_i16_bitcasts_and_half_compares() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i16t = m.int(16);
        let f16t = m.half();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let sink_ty = m.func_ty(void, vec![f16t, i16t, i1t, i1t, i1t]);
        let sink = m.function("test.sink", sink_ty, None, false);

        let b = m.new_block();
        let one_i16 = m.i16(0x3C00);
        let two_h = m.f16(0x4000);
        let nan_h = m.f16(0x7E00);
        let one_h = m.f16(0x3C00);
        let sub_h = m.f16(0x0001);
        let zero_h = m.f16(0x0000);
        let h_from_i = m.cast(b, Cast::Bitcast, one_i16, f16t);
        let i_from_h = m.cast(b, Cast::Bitcast, two_h, i16t);
        let lt = m.cmp(b, pred::OLT, one_h, two_h);
        let nan_ord = m.cmp(b, pred::ORD, nan_h, two_h);
        let sub_gt = m.cmp(b, pred::OGT, sub_h, zero_h);
        m.call(b, sink, vec![h_from_i, i_from_h, lt, nan_ord, sub_gt]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        let Some(sink_call) = m.blocks[b].body.iter().copied().find(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(_, args) if args.len() == 5)
        }) else {
            panic!("missing sink call");
        };
        let Op::Call(_, args) = &m.insts[sink_call as usize].op else {
            unreachable!();
        };
        let args = args.clone();
        assert_eq!(args[0], m.f16(0x3C00));
        assert_eq!(args[1], m.i16(0x4000));
        assert_eq!(args[2], m.bool(true));
        assert_eq!(args[3], m.bool(false));
        assert_eq!(args[4], m.bool(true));
    }

    #[test]
    fn tracks_native_16bit_usage_and_clears_when_dead() {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let a = m.f16(0x3C00);
        let c = m.f16(0x4000);
        let _dead = m.bin(b, Bin::Add, a, c);
        m.terminate(b, Term::Ret);

        assert!(m.usage().native_16bit);
        m.optimise(DEAD);
        assert!(!m.usage().native_16bit);
    }
}

#[cfg(test)]
mod licm_tests {
    use super::*;

    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    fn written(m: &Module) -> usize {
        m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum()
    }

    fn home(m: &Module, v: V) -> Option<usize> {
        let V::Inst(i) = v else { return None };
        (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&i))
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn inst_id(v: V) -> u32 {
        match v {
            V::Inst(i) => i,
            _ => panic!("expected V::Inst, got {v:?}"),
        }
    }

    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        then: usize,
        other: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            then,
            other,
        }
    }

    fn counted(m: &mut Module, b: usize) -> (usize, usize, V) {
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let count = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let eight = m.i32(8);
        let more = m.cmp(head, pred::IULT, next, eight);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.terminate(exit, Term::Ret);
        (head, exit, count)
    }

    #[test]
    fn licm_hoists_pure_invariants_splits_cond_entry_and_respects_traps() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
        let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let (k0, k1, k3, k7, k59, km1) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(3),
            k.m.i32(7),
            k.m.i32(59),
            k.m.i32(u32::MAX),
        );
        let n = k.m.call(k.b, inp, vec![k0, k0]);
        let a = k.m.call(k.b, inp, vec![k1, k0]);
        let d = k.m.call(k.b, inp, vec![k1, k1]); // potentially 0!
        let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(enter, head, exit));

        let idx = k.m.phi(head, i32t);
        let acc = k.m.phi(head, i32t);
        let inv1 = k.m.bin(head, Bin::Mul, a, k3);
        let inv2 = k.m.bin(head, Bin::Add, inv1, k7);
        let inv_div_safe = k.m.bin(head, Bin::UDiv, inv2, k3);
        let inv_cb = k.m.call(head, cb, vec![k59, k0, k1]);
        let unsafe_udiv = k.m.bin(head, Bin::UDiv, a, d);
        let unsafe_sdiv_m1 = k.m.bin(head, Bin::SDiv, a, km1);
        let mem_read = k.m.call(head, k.reads, vec![k0, k1]);
        let lane_op = k.m.call(head, wave, vec![a, k1]);
        let t0 = k.m.bin(head, Bin::Add, acc, inv_div_safe);
        let t1 = k.m.bin(head, Bin::Add, t0, inv_cb);
        let t2 = k.m.bin(head, Bin::Add, t1, mem_read);
        let t3 = k.m.bin(head, Bin::Add, t2, lane_op);
        let t4 = k.m.bin(head, Bin::Xor, t3, unsafe_udiv);
        let next_acc = k.m.bin(head, Bin::Xor, t4, unsafe_sdiv_m1);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, n);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
        k.m.set_phi(acc, vec![(k0, k.b), (next_acc, head)]);

        let final_acc = k.m.phi(exit, i32t);
        k.m.set_phi(final_acc, vec![(k0, k.b), (next_acc, head)]);
        k.m.call(exit, k.writes, vec![k0, final_acc]);
        k.m.terminate(exit, Term::Ret);

        let entry = k.b;
        k.m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else {
            panic!("entry should stay CondBr");
        };
        assert_ne!(ph, head, "conditional entry must split a dedicated preheader");
        assert!(matches!(k.m.blocks[ph].term, Some(Term::Br(h)) if h == head));
        for v in [inv1, inv2, inv_div_safe, inv_cb] {
            assert!(k.m.blocks[ph].body.contains(&inst_id(v)), "{v:?} should hoist");
            assert!(!k.m.blocks[head].body.contains(&inst_id(v)));
        }
        for v in [unsafe_udiv, unsafe_sdiv_m1, mem_read, lane_op] {
            assert!(k.m.blocks[head].body.contains(&inst_id(v)), "{v:?} must stay");
            assert!(!k.m.blocks[ph].body.contains(&inst_id(v)));
        }
        for &p in &k.m.blocks[head].phis {
            let Op::Phi(inc) = &k.m.insts[p as usize].op else { panic!() };
            assert!(inc.iter().any(|&(_, from)| from == ph));
            assert!(!inc.iter().any(|&(_, from)| from == entry));
        }
        k.m.write();
    }

    #[test]
    fn licm_hoists_const_cbuffer_from_conditional_and_rejects_dynamic_row_or_discard() {
        // Part 1: conditional block hoists constant-row `cbufferLoadLegacy`, rejects dynamic row.
        {
            let mut k = kit();
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let hty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let heap = k.m.function("dx.op.createHandleFromHeap", hty, Some(Attr::ReadNone), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let (k0, k1, k3, k4, k59, k218) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(4), k.m.i32(59), k.m.i32(218));
            let no = k.m.bool(false);
            let cond_val = k.m.call(k.b, k.reads, vec![k1, k0]);
            let dyn_row = k.m.call(k.b, k.reads, vec![k3, k0]);
            let handle = k.m.call(k.b, heap, vec![k218, k0, no, no]);
            let (head, guarded, latch, exit) =
                (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let idx = k.m.phi(head, i32t);
            let has = k.m.cmp(head, pred::NE, cond_val, k0);
            k.m.terminate(head, Term::CondBr(has, guarded, latch));
            let const_row = k.m.call(guarded, cb, vec![k59, handle, k3]);
            let inv_dyn_row = k.m.call(guarded, cb, vec![k59, handle, dyn_row]);
            let loop_row = k.m.call(guarded, cb, vec![k59, handle, idx]);
            let s0 = k.m.bin(guarded, Bin::Add, const_row, inv_dyn_row);
            let s1 = k.m.bin(guarded, Bin::Add, s0, loop_row);
            k.m.call(guarded, k.writes, vec![idx, s1]);
            k.m.terminate(guarded, Term::Br(latch));
            let next = k.m.bin(latch, Bin::Add, idx, k1);
            let more = k.m.cmp(latch, pred::IULT, next, k4);
            k.m.terminate(latch, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            assert!(licm_cbuf() >= 1);
            assert!(!k.m.blocks[guarded].body.contains(&inst_id(const_row)));
            assert!(k.m.blocks[k.b].body.contains(&inst_id(const_row)));
            assert!(k.m.blocks[guarded].body.contains(&inst_id(inv_dyn_row)));
            assert!(k.m.blocks[guarded].body.contains(&inst_id(loop_row)));
            k.m.write();
        }

        // Part 2: `dx.op.discard` drops guaranteed status for subsequent cbuffer and dynamic loads.
        {
            let mut k = kit();
            let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
            let dty = k.m.func_ty(void, vec![i32t, i1t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            k.m.ptr(dty);
            let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let arr4 = k.m.array(4, i32t);
            let c_init = k.m.undef(arr4);
            let cg = k.m.constant_global("tbl_d", c_init);
            let (k0, k1, k4, k59, k82) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(59), k.m.i32(82));
            let dyn_idx = k.m.call(k.b, k.reads, vec![k0, k0]);
            let bad = k.m.cmp(k.b, pred::IUGE, dyn_idx, k4);
            let ptr_dyn = k.m.element(k.b, cg, dyn_idx);

            let (head, b1, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let cb_before = k.m.call(head, cb, vec![k59, k0, dyn_idx]);
            k.m.call(head, discard, vec![k82, bad]);
            let cb_after = k.m.call(head, cb, vec![k59, k0, dyn_idx]);
            let load_after = k.m.load(head, ptr_dyn);
            k.m.terminate(head, Term::Br(b1));

            let cb_in_b1 = k.m.call(b1, cb, vec![k59, k0, dyn_idx]);
            let s0 = k.m.bin(b1, Bin::Add, cb_before, cb_after);
            let s1 = k.m.bin(b1, Bin::Add, s0, load_after);
            let s2 = k.m.bin(b1, Bin::Add, s1, cb_in_b1);
            k.m.call(b1, k.writes, vec![iter, s2]);
            let next = k.m.bin(b1, Bin::Add, iter, k1);
            let more = k.m.cmp(b1, pred::IULT, next, k4);
            k.m.terminate(b1, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, b1)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            assert!(k.m.blocks[k.b].body.contains(&inst_id(cb_before)));
            assert!(k.m.blocks[head].body.contains(&inst_id(cb_after)));
            assert!(k.m.blocks[head].body.contains(&inst_id(load_after)));
            assert!(k.m.blocks[b1].body.contains(&inst_id(cb_in_b1)));
            k.m.write();
        }
    }

    #[test]
    fn licm_respects_loop_writes_and_readonly_handles() {
        let build = |ro: bool, with_uav_store: bool| {
            let mut k = kit();
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let bty = k.m.func_ty(i32t, vec![i32t, i32t, i1t]);
            let aty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let lds_arr = k.m.array(4, i32t);
            let props_ty = k.m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
            let bind_ty = k.m.named_struct("dx.types.ResBind", vec![i32t; 4]);
            let bty_bind = k.m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let _ = bty;
            let mk = k.m.function("dx.op.createHandleFromBinding", bty_bind, Some(Attr::ReadNone), false);
            let ann = k.m.function("dx.op.annotateHandle", aty, Some(Attr::ReadNone), false);
            let lds = k.m.global("lds_ro", lds_arr, 3);
            let (k0, k1, k4, k216, k217) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(216), k.m.i32(217));
            let no = k.m.bool(false);
            let class_srv = k.m.i32(0);
            let bind = k.m.aggregate(bind_ty, &[k0, k0, k0, class_srv]);
            let kind = k.m.i32(if ro { 11 } else { 0x100B }); // RawBuffer SRV vs UAV
            let props = k.m.aggregate(props_ty, &[kind, k0]);
            let h = k.m.call(k.b, mk, vec![k217, bind, k0, no]);
            let ah = k.m.call(k.b, ann, vec![k216, h, props]);
            let (head, exit) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let buf_ld = k.m.call(head, k.reads, vec![k1, ah]);
            if with_uav_store {
                k.m.call(head, k.writes, vec![k0, buf_ld]);
            }
            let p0 = k.m.element(head, lds, k0);
            let _lds_use = k.m.load(head, p0);
            let next = k.m.bin(head, Bin::Add, iter, k1);
            let more = k.m.cmp(head, pred::IULT, next, k4);
            k.m.terminate(head, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, head)]);
            k.m.call(exit, k.writes, vec![k0, buf_ld]);
            k.m.terminate(exit, Term::Ret);
            let entry = k.b;
            k.m.optimise(LICM);
            (k.m, entry, head, buf_ld)
        };

        // RO SRV handle in a write-free loop hoists.
        let (m, entry, head, buf_ld) = build(true, false);
        assert!(m.blocks[entry].body.contains(&inst_id(buf_ld)));
        assert!(!m.blocks[head].body.contains(&inst_id(buf_ld)));
        m.write();

        // RW/UAV handle OR loop containing writes must stay inside the loop.
        for (ro, has_write) in [(false, false), (true, true)] {
            let (m, entry, head, buf_ld) = build(ro, has_write);
            assert!(m.blocks[head].body.contains(&inst_id(buf_ld)));
            assert!(!m.blocks[entry].body.contains(&inst_id(buf_ld)));
            m.write();
        }
    }

    #[test]
    fn barriers_drop_adjacent_and_rar_lds_barriers_while_preserving_waw_war_and_side_effects() {
        let trace_ops = |m: &Module, b: usize| -> String {
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier" => Some('B'),
                    Op::Load(_) => Some('R'),
                    Op::Store(..) => Some('W'),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => Some('A'),
                    _ => None,
                })
                .collect()
        };

        // 1) Adjacent covering barrier collapse + WAW/WAR separation.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let (op80, m9, m1, z) = (k.m.i32(80), k.m.i32(9), k.m.i32(1), k.m.i32(0));
            k.m.call(k.b, barrier, vec![op80, m1]);
            k.m.call(k.b, barrier, vec![op80, m9]);
            k.m.call(k.b, barrier, vec![op80, m9]);
            k.m.call(k.b, k.writes, vec![z, z]);
            k.m.call(k.b, barrier, vec![op80, m9]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(BARRIERS);
            let modes: Vec<u32> = k.m.blocks[k.b]
                .body
                .iter()
                .filter_map(|&idx| k.m.barrier_mode(idx))
                .collect();
            assert_eq!(modes, vec![9, 9]);
            k.m.write();
        }

        // 2) RAR LDS barrier coalescing: `BWBRBRBWBR` -> `BWBRRBWBR`, and Ret tail `BWBRBR` -> `BWBRR`.
        for passes in [BARRIERS, ALL] {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(8, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            let pure_v = k.m.call(k.b, k.pure, vec![r1, k1]);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p0);
            let next_v = k.m.bin(k.b, Bin::Add, pure_v, k1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, next_v);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r3 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.call(k.b, k.writes, vec![r3, k0]);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise(passes);
            assert_eq!(trace_ops(&k.m, k.b), "BWBRRBWBR");
            k.m.write();
        }

        // 2b) RAR tail before `Ret` across non-atomic UAV store (`BWBRBR` -> `BWBRR`).
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds_tail", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(BARRIERS);
            assert_eq!(trace_ops(&k.m, k.b), "BWBRR");
            k.m.write();
        }

        // 3) Negative: `BWBRBWBR` and intervening atomics/reads/wave ops keep all 4 barriers.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, r1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            assert_eq!(trace_ops(&k.m, k.b), "BWBRBWBR");
            k.m.write();
        }
    }

    #[test]
    fn hoist_handles_moves_loop_and_sibling_handles_and_respects_traps_and_single_branch() {
        // 1) Sibling diamond handles with constant-row `cbufferLoadLegacy` hoist & deduplicate,
        //    while non-uniform handle and trapping `UDiv`/dynamic-row `cbufferLoadLegacy` stay.
        {
            let Diamond {
                k:
                    Kit {
                        mut m,
                        b: entry,
                        writes,
                        ..
                    },
                x,
                y,
                then,
                other,
            } = diamond();
            let (i32t, i1t) = (m.int(32), m.int(1));
            let cfty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let cb = m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let bty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let bin = m.function("dx.op.binary.i32", bty, Some(Attr::ReadNone), false);
            let hfty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann, op_cb, op_umin) = (m.i32(218), m.i32(216), m.i32(59), m.i32(40));
            let (zero, slot, off, limit, props) =
                (m.i32(0), m.i32(0), m.i32(4), m.i32(63), m.i32(1));
            let (no, yes) = (m.bool(false), m.bool(true));

            let r1 = m.call(then, cb, vec![op_cb, slot, zero]);
            let add1 = m.bin(then, Bin::Add, r1, off);
            let idx1 = m.call(then, bin, vec![op_umin, add1, limit]);
            let h1 = m.call(then, heap, vec![op_heap, idx1, no, no]);
            let a1 = m.call(then, ann, vec![op_ann, h1, props]);
            m.call(then, writes, vec![a1, off]);

            let r2 = m.call(other, cb, vec![op_cb, slot, zero]);
            let add2 = m.bin(other, Bin::Add, r2, off);
            let idx2 = m.call(other, bin, vec![op_umin, add2, limit]);
            let h2 = m.call(other, heap, vec![op_heap, idx2, no, no]);
            let a2 = m.call(other, ann, vec![op_ann, h2, props]);
            m.call(other, writes, vec![a2, off]);

            let h_nu = m.call(then, heap, vec![op_heap, idx1, no, yes]);
            m.call(then, writes, vec![h_nu, off]);
            let dyn_r1 = m.call(then, cb, vec![op_cb, slot, x]);
            let h_dr1 = m.call(then, heap, vec![op_heap, dyn_r1, no, no]);
            m.call(then, writes, vec![h_dr1, off]);
            let q1 = m.bin(then, Bin::UDiv, x, y);
            let h_div1 = m.call(then, heap, vec![op_heap, q1, no, no]);
            m.call(then, writes, vec![h_div1, off]);

            let dyn_r2 = m.call(other, cb, vec![op_cb, slot, x]);
            let h_dr2 = m.call(other, heap, vec![op_heap, dyn_r2, no, no]);
            m.call(other, writes, vec![h_dr2, off]);
            let q2 = m.bin(other, Bin::UDiv, x, y);
            let h_div2 = m.call(other, heap, vec![op_heap, q2, no, no]);
            m.call(other, writes, vec![h_div2, off]);

            let before = written(&m);
            m.optimise(HOIST | REUSE | DEAD);
            let shared = stores(&m, then)[0][0];
            assert_eq!(shared, stores(&m, other)[0][0]);
            assert_eq!(home(&m, shared), Some(entry));
            assert_eq!(home(&m, h_nu), Some(then));
            assert_eq!(home(&m, dyn_r1), Some(then));
            assert_eq!(home(&m, h_dr1), Some(then));
            assert_eq!(home(&m, dyn_r2), Some(other));
            assert_eq!(home(&m, h_dr2), Some(other));
            assert_eq!(home(&m, q1), Some(then));
            assert_eq!(home(&m, h_div1), Some(then));
            assert_eq!(home(&m, q2), Some(other));
            assert_eq!(home(&m, h_div2), Some(other));
            assert_eq!(written(&m), before - 5);
            m.write();
        }

        // 2) Loop-invariant handle chain hoists to entry preheader.
        {
            let mut k = kit();
            let (head, _exit, _count) = counted(&mut k.m, k.b);
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let hfty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = k.m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = k.m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann, op_cb, slot, props, off) =
                (k.m.i32(218), k.m.i32(216), k.m.i32(59), k.m.i32(0), k.m.i32(1), k.m.i32(4));
            let no = k.m.bool(false);

            let cb_idx = k.m.call(head, cb, vec![op_cb, slot, off]);
            let idx = k.m.bin(head, Bin::Add, cb_idx, off);
            let h = k.m.call(head, heap, vec![op_heap, idx, no, no]);
            let a = k.m.call(head, ann, vec![op_ann, h, props]);
            k.m.call(head, k.writes, vec![a, off]);

            k.m.optimise(HOIST);
            assert_eq!(home(&k.m, cb_idx), Some(k.b));
            assert_eq!(home(&k.m, idx), Some(k.b));
            assert_eq!(home(&k.m, h), Some(k.b));
            assert_eq!(home(&k.m, a), Some(k.b));
            assert_eq!(body(&k.m, head), 3);
            k.m.write();
        }

        // 3) Single non-loop branch handle stays put.
        {
            let Diamond {
                k: Kit { mut m, writes, .. },
                then,
                ..
            } = diamond();
            let (i32t, i1t) = (m.int(32), m.int(1));
            let cfty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let cb = m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let hfty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann, op_cb, slot, props, off) =
                (m.i32(218), m.i32(216), m.i32(59), m.i32(0), m.i32(1), m.i32(4));
            let no = m.bool(false);
            let r = m.call(then, cb, vec![op_cb, slot, off]);
            let h = m.call(then, heap, vec![op_heap, r, no, no]);
            let a = m.call(then, ann, vec![op_ann, h, props]);
            m.call(then, writes, vec![a, off]);

            m.optimise(HOIST | REUSE | DEAD);
            assert_eq!(home(&m, r), Some(then));
            assert_eq!(home(&m, h), Some(then));
            assert_eq!(home(&m, a), Some(then));
            m.write();
        }
    }
}

/// Where an instruction's result is read: by another instruction, or at
/// the end of a block (a join's value from that block, a branch's
/// condition).
#[derive(Clone, Copy)]
enum Reader {
    Inst(u32),
    End(usize),
}

/// The calls a sunk read may pass: outputs, which no read of memory sees.
const OUTPUTS: [&str; 6] = [
    "storeOutput",
    "storePatchConstant",
    "storeVertexOutput",
    "storePrimitiveOutput",
    "emitIndices",
    "setMeshOutputCounts",
];

/// The reads of memory a sunk read may be: none takes a derivative.
const SUNK_READS: [&str; 5] = [
    "rawBufferLoad",
    "bufferLoad",
    "textureLoad",
    "sampleLevel",
    "textureGather",
];

fn is_quad_or_deriv_name(n: &str) -> bool {
    n.starts_with("deriv")
        || n.starts_with("quad")
        || n.starts_with("wave")
        || n == "sample"
        || n.starts_with("sample.")
        || n == "sampleBias"
        || n.starts_with("sampleBias.")
        || n == "sampleCmp"
        || n.starts_with("sampleCmp.")
        || n == "calculateLOD"
        || n.starts_with("calculateLOD.")
        || n == "checkAccessFullyMapped"
        || n.starts_with("checkAccessFullyMapped.")
}

impl Module {
    /// Whether `p` traces through `Gep` chains to a private (`space == 0`) or
    /// LDS (`space == 3`) global variable.
    fn is_private_or_lds_ptr(&self, mut p: V) -> bool {
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => {
                    let g = &self.globals[g as usize];
                    return g.init.is_none() && matches!(g.space, 0 | 3);
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Gep(_, base, _) => p = base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// Moves reads of constant buffers, stage inputs, view dimensions,
    /// constant/zero-arg system values, and (along write-free paths) buffers
    /// and images, with the casts and fields taken of them, down to the block
    /// where their result is first needed: the nearest block every reader's
    /// block is dominated by, before its first reader there. Never into a loop
    /// the value was not computed in, and never across a memory write or a
    /// non-TGSM barrier on any path from a memory read to its destination.
    /// Cross-block sinking is blocked when the value transitively reaches a
    /// quad-derivative, wave, or implicit-LOD texture op.
    /// One walk, readers before what they read. Returns how many moved.
    pub(crate) fn sink(&mut self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        // The blocks of each natural loop, one set per header.
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut blocks = vec![false; n];
                        blocks[h] = true;
                        loops.push((h, blocks));
                        loops.len() - 1
                    }
                };
                let mut stack = vec![b];
                while let Some(x) = stack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        stack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        let mut depth = vec![0usize; n];
        for &b in &tree.order[1..] {
            depth[b] = depth[tree.idom[b]] + 1;
        }
        let mut is_write = vec![false; self.insts.len()];
        let mut has_write = vec![false; n];
        let mut first_write_pos = vec![None::<usize>; n];
        let mut last_write_pos = vec![None::<usize>; n];
        let mut sunk = vec![false; self.funcs.len()];
        let mut is_sunk_read_fn = vec![false; self.funcs.len()];
        let mut is_sysval_fn = vec![false; self.funcs.len()];
        let mut is_quad_fn = vec![false; self.funcs.len()];
        let mut has_quad = false;
        {
            let name = |f: usize| {
                let name = &self.funcs[f].name;
                name.strip_prefix("dx.op.").unwrap_or(name)
            };
            for f in 0..self.funcs.len() {
                let n = name(f);
                let base = n.split('.').next().unwrap_or(n);
                if is_quad_or_deriv_name(n) {
                    is_quad_fn[f] = true;
                    has_quad = true;
                }
                match effects[f] {
                    Effect::Pure => {
                        if matches!(base, "cbufferLoadLegacy" | "getDimensions" | "loadInput") {
                            sunk[f] = true;
                        } else if matches!(
                            base,
                            "threadId"
                                | "threadIdInGroup"
                                | "groupId"
                                | "flattenedThreadIdInGroup"
                                | "coverage"
                                | "sampleIndex"
                                | "isFrontFace"
                        ) {
                            sunk[f] = true;
                            is_sysval_fn[f] = true;
                        }
                    }
                    Effect::Reads => {
                        if SUNK_READS.iter().any(|r| n.starts_with(r)) {
                            sunk[f] = true;
                            is_sunk_read_fn[f] = true;
                        }
                    }
                    _ => {}
                }
            }
            let is_write_inst = |i: u32| -> bool {
                match &self.insts[i as usize].op {
                    Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => {
                        !self.is_private_or_lds_ptr(*p)
                    }
                    Op::Call(f, args) => {
                        let f = *f as usize;
                        if effects[f] != Effect::Writes {
                            return false;
                        }
                        let n = name(f);
                        if OUTPUTS.iter().any(|o| n.starts_with(o)) {
                            return false;
                        }
                        if n == "barrier"
                            && args.len() == 2
                            && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                            && self.int_k(args[1]).is_some_and(|(_, m)| m == 8)
                        {
                            return false;
                        }
                        true
                    }
                    _ => false,
                }
            };
            for &b in &tree.order {
                for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                    if is_write_inst(i) {
                        is_write[i as usize] = true;
                        has_write[b] = true;
                        first_write_pos[b].get_or_insert(pos);
                        last_write_pos[b] = Some(pos);
                    }
                }
            }
        }
        let movable = |op: &Op| match op {
            Op::Cast(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let f = *f as usize;
                sunk[f] && (!is_sysval_fn[f] || args.iter().all(|&a| matches!(a, V::Const(_))))
            }
            _ => false,
        };
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut readers: Vec<Vec<Reader>> = vec![Vec::new(); self.insts.len()];
        // Read on an edge from a block the entry does not reach: stays.
        let mut pinned = vec![false; self.insts.len()];
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = b;
            }
            for &i in &blk.phis {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(j) = v {
                            readers[j as usize].push(Reader::End(from));
                            pinned[j as usize] |= tree.idom[from] == usize::MAX;
                        }
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        readers[j as usize].push(Reader::Inst(i));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(j), ..)) = blk.term {
                readers[j as usize].push(Reader::End(b));
            }
        }
        let feeds_quad = if has_quad {
            let mut feeds = vec![false; self.insts.len()];
            let mut q = Vec::new();
            for &blk_id in &tree.order {
                let blk = &self.blocks[blk_id];
                for &inst_id in blk.phis.iter().chain(&blk.body) {
                    if let Op::Call(f, _) = &self.insts[inst_id as usize].op
                        && is_quad_fn[*f as usize]
                        && !feeds[inst_id as usize]
                    {
                        feeds[inst_id as usize] = true;
                        q.push(inst_id);
                    }
                }
            }
            while let Some(u) = q.pop() {
                for_each_operand(&self.insts[u as usize].op, |v| {
                    if let V::Inst(j) = v
                        && !feeds[j as usize]
                    {
                        feeds[j as usize] = true;
                        q.push(j);
                    }
                });
            }
            feeds
        } else {
            Vec::new()
        };
        let common = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };
        let mut visit_mark = vec![0u32; n];
        let mut mark = 0u32;
        let mut stack = Vec::new();
        let mut moved = 0;
        for &b in tree.order.iter().rev() {
            for &i in self.blocks[b].body.clone().iter().rev() {
                if !movable(&self.insts[i as usize].op)
                    || readers[i as usize].is_empty()
                    || pinned[i as usize]
                {
                    continue;
                }
                let is_read = matches!(
                    &self.insts[i as usize].op,
                    Op::Call(f, _) if is_sunk_read_fn[*f as usize]
                );
                let at = |r: &Reader| match *r {
                    Reader::Inst(u) => home[u as usize],
                    Reader::End(e) => e,
                };
                let rs = &readers[i as usize];
                let mut to = rs[1..].iter().fold(at(&rs[0]), |t, r| common(t, at(r)));
                while loops.iter().any(|l| l.1[to] && !l.1[b]) {
                    to = tree.idom[to];
                }
                let first = |body: &[u32]| {
                    rs.iter()
                        .filter_map(|r| match *r {
                            Reader::Inst(u) if home[u as usize] == to => {
                                body.iter().position(|&x| x == u)
                            }
                            _ => None,
                        })
                        .min()
                        .unwrap_or(body.len())
                };
                let Some(cur) = self.blocks[b].body.iter().position(|&x| x == i) else {
                    continue;
                };
                if to == b {
                    let pos = first(self.blocks[b].body.as_slice());
                    if pos <= cur + 1 {
                        continue;
                    }
                    if is_read {
                        let clear = !has_write[b]
                            || first_write_pos[b].is_some_and(|w| w >= pos)
                            || last_write_pos[b].is_some_and(|w| w <= cur)
                            || !self.blocks[b].body[cur + 1..pos]
                                .iter()
                                .any(|&x| is_write[x as usize]);
                        if !clear {
                            continue;
                        }
                    }
                    let body = &mut self.blocks[b].body;
                    body.remove(cur);
                    body.insert(pos - 1, i);
                    if let Some(fw) = &mut first_write_pos[b]
                        && *fw > cur
                        && *fw < pos
                    {
                        *fw -= 1;
                    }
                    if let Some(lw) = &mut last_write_pos[b]
                        && *lw > cur
                        && *lw < pos
                    {
                        *lw -= 1;
                    }
                } else {
                    if feeds_quad.get(i as usize).copied().unwrap_or(false) {
                        continue;
                    }
                    let pos = first(self.blocks[to].body.as_slice());
                    if is_read {
                        if last_write_pos[b].is_some_and(|w| w > cur)
                            || first_write_pos[to].is_some_and(|w| w < pos)
                        {
                            continue;
                        }
                        if !tree.preds[to].iter().all(|&p| p == b) {
                            if mark == u32::MAX {
                                visit_mark.fill(0);
                                mark = 0;
                            }
                            mark += 1;
                            visit_mark[b] = mark;
                            visit_mark[to] = mark;
                            stack.clear();
                            let mut blocked = false;
                            for &p in &tree.preds[to] {
                                if p == to {
                                    blocked = true;
                                    break;
                                }
                                if visit_mark[p] != mark {
                                    visit_mark[p] = mark;
                                    stack.push(p);
                                }
                            }
                            while !blocked && let Some(u) = stack.pop() {
                                if has_write[u] {
                                    blocked = true;
                                    break;
                                }
                                for &p in &tree.preds[u] {
                                    // Reaching `to` again without passing through `b`
                                    // means `to` lies on a cycle (including irreducible
                                    // multi-entry cycles) that `b` is outside of; a
                                    // sunk read could observe a store after `pos` on
                                    // re-entry.
                                    if p == to {
                                        blocked = true;
                                        break;
                                    }
                                    if visit_mark[p] != mark {
                                        visit_mark[p] = mark;
                                        stack.push(p);
                                    }
                                }
                            }
                            if blocked {
                                continue;
                            }
                        }
                    }
                    self.blocks[b].body.remove(cur);
                    if let Some(fw) = &mut first_write_pos[b]
                        && *fw > cur
                    {
                        *fw -= 1;
                    }
                    if let Some(lw) = &mut last_write_pos[b]
                        && *lw > cur
                    {
                        *lw -= 1;
                    }
                    self.blocks[to].body.insert(pos, i);
                    if let Some(fw) = &mut first_write_pos[to]
                        && *fw >= pos
                    {
                        *fw += 1;
                    }
                    if let Some(lw) = &mut last_write_pos[to]
                        && *lw >= pos
                    {
                        *lw += 1;
                    }
                    home[i as usize] = to;
                }
                moved += 1;
            }
        }
        moved
    }
}

#[cfg(test)]
mod sink_tests {
    use super::*;

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    fn home(m: &Module, v: V) -> Option<usize> {
        let V::Inst(i) = v else { return None };
        (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&i))
    }

    fn counted(m: &mut Module, b: usize) -> (usize, usize, V) {
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let count = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let eight = m.i32(8);
        let more = m.cmp(head, pred::IULT, next, eight);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.terminate(exit, Term::Ret);
        (head, exit, count)
    }

    fn sink_kit() -> (Kit, V, V) {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let out = k.m.function("dx.op.storeVertexOutput.i32", fty, Some(Attr::NoUnwind), false);
        (k, cb, out)
    }

    #[test]
    fn reads_go_down_to_the_block_that_needs_them() {
        let (Kit { mut m, b, reads, .. }, cb, out) = sink_kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let (float, i32t) = (m.float(), m.int(32));
        let c = m.call(b, cb, vec![one, two]);
        let r = m.call(b, reads, vec![one, two]);
        let f = m.cast(b, Cast::UiToFp, r, float);
        let back = m.cast(b, Cast::FpToUi, f, i32t);
        let early = m.call(b, reads, vec![two, one]);
        let go = m.cmp(b, pred::NE, early, one);
        let (then, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(go, then, exit));
        let sum = m.bin(then, Bin::Add, c, back);
        m.call(then, out, vec![sum, one]);
        m.terminate(then, Term::Br(exit));
        m.terminate(exit, Term::Ret);
        assert_eq!(m.sink(), 4);
        for v in [c, r, f, back] {
            assert_eq!(home(&m, v), Some(then), "{v:?} is read where it is needed");
        }
        assert_eq!(home(&m, early), Some(b), "the branch reads it");
        let V::Inst(s) = sum else { unreachable!() };
        let order: Vec<u32> = m.blocks[then].body.clone();
        let at = |v: V| {
            let V::Inst(i) = v else { unreachable!() };
            order.iter().position(|&x| x == i).unwrap()
        };
        assert!(at(r) < at(f) && at(f) < at(back) && at(back) < at(sum));
        assert_eq!(order.iter().position(|&x| x == s), Some(order.len() - 2));
        m.write();
    }

    #[test]
    fn reads_stay_out_of_loops_and_where_memory_is_stored() {
        let (Kit { mut m, b, reads, writes }, cb, _) = sink_kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let c = m.call(b, cb, vec![one, two]);
        let r = m.call(b, reads, vec![one, two]);
        let first = m.bin(b, Bin::Add, one, two);
        let (head, exit, count) = counted(&mut m, b);
        let sum = m.bin(head, Bin::Add, count, r);
        let sum = m.bin(head, Bin::Add, sum, c);
        m.call(head, writes, vec![sum, first]);
        let late = m.call(b, cb, vec![two, two]);
        let late_read = m.call(b, reads, vec![two, two]);
        let after = m.bin(exit, Bin::Add, late, late_read);
        m.call(exit, writes, vec![after, one]);
        assert_eq!(m.sink(), 3);
        assert_eq!(home(&m, r), Some(b));
        assert_eq!(home(&m, c), Some(b));
        assert_eq!(
            m.blocks[b].body.last(),
            Some(&match c {
                V::Inst(i) => i,
                _ => unreachable!(),
            })
        );
        assert_eq!(home(&m, late), Some(exit), "a constant buffer cannot change");
        assert_eq!(home(&m, late_read), Some(b), "the loop body stores to memory");
        m.write();
    }

    #[test]
    fn sink_allows_private_lds_and_tgsm_barrier_but_blocks_on_uav_writes() {
        use super::super::Rmw;
        let build = |blocker: Option<&str>| {
            let mut m = Module::default();
            let i32t = m.int(32);
            let f32t = m.float();
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let rty = m.func_ty(i32t, vec![i32t, i32t]);
            let fty = m.func_ty(f32t, vec![i32t, i32t]);
            let wty = m.func_ty(void, vec![i32t, i32t]);
            let bty = m.func_ty(void, vec![i32t, i32t]);
            let raw_ld = m.function("dx.op.rawBufferLoad.i32", rty, Some(Attr::ReadOnly), false);
            let tex_ld = m.function("dx.op.textureLoad.f32", fty, Some(Attr::ReadOnly), false);
            let smp_lv = m.function("dx.op.sampleLevel.f32", fty, Some(Attr::ReadOnly), false);
            let out = m.function("dx.op.storeOutput.f32", wty, Some(Attr::NoUnwind), false);
            let barrier = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let blk_fn = blocker.map(|n| m.function(n, wty, Some(Attr::NoUnwind), false));

            let arr = m.array(4, i32t);
            let priv_g = m.global("priv", arr, 0);
            let lds_g = m.global("lds", arr, 3);
            let (entry, then, exit) = (m.new_block(), m.new_block(), m.new_block());
            let (zero, one, k8, k80) = (m.i32(0), m.i32(1), m.i32(8), m.i32(80));

            let r1 = m.call(entry, raw_ld, vec![zero, one]);
            let r2 = m.call(entry, tex_ld, vec![zero, one]);
            let r3 = m.call(entry, smp_lv, vec![one, zero]);

            // Private (space 0) and LDS (space 3) stores/atomics + TGSM barrier (mode 8).
            let pp = m.element(entry, priv_g, zero);
            m.store(entry, pp, one);
            m.atomic(entry, Rmw::Add, pp, one);
            let lp = m.element(entry, lds_g, zero);
            m.store(entry, lp, one);
            m.cmpxchg(entry, lp, zero, one);
            m.call(entry, barrier, vec![k80, k8]);

            if let Some(bf) = blk_fn {
                if blocker == Some("dx.op.barrier") {
                    let k3 = m.i32(1 | 2);
                    m.call(entry, bf, vec![k80, k3]);
                } else {
                    m.call(entry, bf, vec![zero, one]);
                }
            }

            let early = m.call(entry, raw_ld, vec![one, one]);
            let cond = m.cmp(entry, pred::NE, early, zero);
            m.terminate(entry, Term::CondBr(cond, then, exit));
            let r2i = m.cast(then, Cast::FpToUi, r2, i32t);
            let r3i = m.cast(then, Cast::FpToUi, r3, i32t);
            let s = m.bin(then, Bin::Add, r1, r2i);
            let s = m.bin(then, Bin::Add, s, r3i);
            m.call(then, out, vec![s, zero]);
            m.terminate(then, Term::Br(exit));
            m.terminate(exit, Term::Ret);
            (m, then, [r1, r2, r3])
        };

        let (mut m, then, reads) = build(None);
        assert!(m.sink() >= 3);
        for v in reads {
            assert_eq!(home(&m, v), Some(then), "{v:?} should sink past private/LDS/TGSM");
        }
        for blocker in ["dx.op.rawBufferStore.i32", "dx.op.textureStore.f32", "dx.op.barrier"] {
            let (mut m, then, reads) = build(Some(blocker));
            m.sink();
            for v in reads {
                assert_ne!(home(&m, v), Some(then), "{blocker} must prevent sinking {v:?}");
            }
        }
    }

    #[test]
    fn sink_blocks_reads_across_diamond_with_write_on_one_side() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        let wty = m.func_ty(void, vec![i32t, i32t]);
        let cb = m.function("dx.op.cbufferLoadLegacy.i32", rty, Some(Attr::ReadOnly), false);
        let raw_ld = m.function("dx.op.rawBufferLoad.i32", rty, Some(Attr::ReadOnly), false);
        let tex_ld = m.function("dx.op.textureLoad.i32", rty, Some(Attr::ReadOnly), false);
        let uav_store = m.function("dx.op.rawBufferStore.i32", wty, Some(Attr::NoUnwind), false);

        let (entry, left, right, merge) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let (zero, one) = (m.i32(0), m.i32(1));

        let cb_r = m.call(entry, cb, vec![zero, one]);
        let srv_r = m.call(entry, raw_ld, vec![zero, one]);
        let tex_r = m.call(entry, tex_ld, vec![one, zero]);
        let cond_ld = m.call(entry, raw_ld, vec![one, one]);
        let cond = m.cmp(entry, pred::NE, cond_ld, zero);
        m.terminate(entry, Term::CondBr(cond, left, right));

        m.terminate(left, Term::Br(merge));
        m.call(right, uav_store, vec![zero, one]);
        m.terminate(right, Term::Br(merge));

        let s1 = m.bin(merge, Bin::Add, srv_r, tex_r);
        let s2 = m.bin(merge, Bin::Add, s1, cb_r);
        m.call(merge, uav_store, vec![s2, zero]);
        m.terminate(merge, Term::Ret);

        assert_eq!(m.sink(), 1, "only the constant-buffer load may cross the diamond");
        assert_eq!(home(&m, cb_r), Some(merge));
        assert_eq!(home(&m, srv_r), Some(entry));
        assert_eq!(home(&m, tex_r), Some(entry));
        m.write();
    }

    #[test]
    fn sink_moves_safe_load_inputs_dims_and_sysvals_but_guards_quad_uses() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let i8t = k.m.int(8);
        let i1t = k.m.int(1);
        let f32t = k.m.float();
        let dims_ty = k.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let res_ret = k.m.named_struct("dx.types.ResRet.f32", vec![f32t; 4]);

        let li_ty = k.m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_fn = k.m.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let dims_fn_ty = k.m.func_ty(dims_ty, vec![i32t, i32t, i32t]);
        let dims_fn = k.m.function("dx.op.getDimensions", dims_fn_ty, Some(Attr::ReadOnly), false);
        let tid_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = k.m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let tig_fn = k.m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
        let gid_fn = k.m.function("dx.op.groupId.i32", tid_ty, Some(Attr::ReadNone), false);
        let z_ty = k.m.func_ty(i32t, vec![i32t]);
        let flat_fn =
            k.m.function("dx.op.flattenedThreadIdInGroup.i32", z_ty, Some(Attr::ReadNone), false);
        let cov_fn = k.m.function("dx.op.coverage.i32", z_ty, Some(Attr::ReadNone), false);
        let sidx_fn = k.m.function("dx.op.sampleIndex.i32", z_ty, Some(Attr::ReadNone), false);
        let ff_ty = k.m.func_ty(i1t, vec![i32t]);
        let ff_fn = k.m.function("dx.op.isFrontFace.i1", ff_ty, Some(Attr::ReadNone), false);
        let deriv_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        let deriv_fn = k.m.function("dx.op.derivFineX.f32", deriv_ty, Some(Attr::ReadNone), false);
        let samp_ty = k.m.func_ty(res_ret, vec![i32t, i32t, f32t]);
        let samp_fn = k.m.function("dx.op.sample.f32", samp_ty, Some(Attr::ReadOnly), false);
        let samp_lvl_fn =
            k.m.function("dx.op.sampleLevel.f32", samp_ty, Some(Attr::ReadOnly), false);

        let entry = k.b;
        let (then, other, merge) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        let (zero, one, two, three) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(3));
        let c0 = k.m.i8(0);
        let iu = k.m.undef(i32t);
        let (k4, k60, k62, k72, k83) = (k.m.i32(4), k.m.i32(60), k.m.i32(62), k.m.i32(72), k.m.i32(83));
        let (k89, k90, k91, k93, k94, k95, k96) = (
            k.m.i32(89),
            k.m.i32(90),
            k.m.i32(91),
            k.m.i32(93),
            k.m.i32(94),
            k.m.i32(95),
            k.m.i32(96),
        );

        let in_same = k.m.call(entry, li_fn, vec![k4, zero, zero, c0, iu]);
        let in_safe = k.m.call(entry, li_fn, vec![k4, one, zero, c0, iu]);
        let in_deriv = k.m.call(entry, li_fn, vec![k4, two, zero, c0, iu]);
        let in_sample = k.m.call(entry, li_fn, vec![k4, three, zero, c0, iu]);
        let dims = k.m.call(entry, dims_fn, vec![k72, zero, iu]);
        let tid = k.m.call(entry, tid_fn, vec![k93, zero]);
        let tig = k.m.call(entry, tig_fn, vec![k95, zero]);
        let gid = k.m.call(entry, gid_fn, vec![k94, zero]);
        let flat = k.m.call(entry, flat_fn, vec![k96]);
        let cov = k.m.call(entry, cov_fn, vec![k91]);
        let sidx = k.m.call(entry, sidx_fn, vec![k90]);
        let ff = k.m.call(entry, ff_fn, vec![k89]);

        let cond_src = k.m.call(entry, k.reads, vec![zero, one]);
        k.m.call(entry, k.writes, vec![cond_src, zero]);
        let d_same = k.m.call(entry, deriv_fn, vec![k83, in_same]);
        let d_same_i = k.m.cast(entry, Cast::Bitcast, d_same, i32t);
        let cond = k.m.cmp(entry, pred::NE, cond_src, d_same_i);
        k.m.terminate(entry, Term::CondBr(cond, then, other));

        let s_safe = k.m.call(then, samp_lvl_fn, vec![k62, zero, in_safe]);
        let s_safe_f = k.m.extract(then, s_safe, 0);
        let d_branch = k.m.call(then, deriv_fn, vec![k83, in_deriv]);
        let sum_f = k.m.bin(then, Bin::Add, s_safe_f, d_branch);
        let sum_i = k.m.cast(then, Cast::Bitcast, sum_f, i32t);
        let dim0 = k.m.extract(then, dims, 0);
        let ff_i = k.m.cast(then, Cast::ZExt, ff, i32t);
        let mut acc = k.m.bin(then, Bin::Add, sum_i, dim0);
        for sv in [tid, tig, gid, flat, cov, sidx, ff_i] {
            acc = k.m.bin(then, Bin::Add, acc, sv);
        }
        k.m.call(then, k.writes, vec![acc, zero]);
        k.m.terminate(then, Term::Br(merge));

        let s_imp = k.m.call(other, samp_fn, vec![k60, zero, in_sample]);
        let s_imp_f = k.m.extract(other, s_imp, 0);
        let s_imp_i = k.m.cast(other, Cast::Bitcast, s_imp_f, i32t);
        k.m.call(other, k.writes, vec![s_imp_i, one]);
        k.m.terminate(other, Term::Br(merge));

        let dims_loop = k.m.call(merge, dims_fn, vec![k72, one, iu]);
        let (head, exit, count) = counted(&mut k.m, merge);
        let dl0 = k.m.extract(head, dims_loop, 0);
        let lsum = k.m.bin(head, Bin::Add, count, dl0);
        k.m.call(head, k.writes, vec![lsum, two]);
        let _ = exit;

        k.m.sink();
        assert_eq!(home(&k.m, in_same), Some(entry));
        let (V::Inst(in_same_i), V::Inst(d_same_idx)) = (in_same, d_same) else {
            unreachable!()
        };
        let pos_in = k.m.blocks[entry].body.iter().position(|&x| x == in_same_i).unwrap();
        let pos_d = k.m.blocks[entry].body.iter().position(|&x| x == d_same_idx).unwrap();
        assert_eq!(pos_in + 1, pos_d);

        for v in [in_safe, dims, tid, tig, gid, flat, cov, sidx, ff] {
            assert_eq!(home(&k.m, v), Some(then), "{v:?} should sink to `then`");
        }
        assert_eq!(home(&k.m, in_deriv), Some(entry));
        assert_eq!(home(&k.m, in_sample), Some(entry));
        assert_eq!(home(&k.m, dims_loop), Some(merge));
        k.m.write();
    }

    #[test]
    fn sink_blocks_isbe_raw_buffer_loads_and_casts_feeding_quad_ops() {
        let mut k = kit();
        let (i32t, i8t, f32t) = (k.m.int(32), k.m.int(8), k.m.float());
        let res_ret = k.m.named_struct("dx.types.ResRet.f32", vec![f32t; 4]);
        let raw_ty = k.m.func_ty(res_ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        let deriv_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        let samp_ty = k.m.func_ty(res_ret, vec![i32t, i32t, f32t]);
        let raw_fn = k.m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
        let deriv_fn = k.m.function("dx.op.derivFineX.f32", deriv_ty, Some(Attr::ReadNone), false);
        let samp_fn = k.m.function("dx.op.sample.f32", samp_ty, Some(Attr::ReadOnly), false);
        let samp_bias_fn =
            k.m.function("dx.op.sampleBias.f32", samp_ty, Some(Attr::ReadOnly), false);
        let samp_cmp_fn =
            k.m.function("dx.op.sampleCmp.f32", samp_ty, Some(Attr::ReadOnly), false);
        let calc_lod_fn =
            k.m.function("dx.op.calculateLOD.f32", deriv_ty, Some(Attr::ReadOnly), false);
        let samp_lvl_fn =
            k.m.function("dx.op.sampleLevel.f32", samp_ty, Some(Attr::ReadOnly), false);

        let entry = k.b;
        let (br_deriv, br_samp, br_bias, br_cmp, br_lod, br_safe, merge) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        let (k0, k1, k4, k60, k61, k62, k64, k83, k139) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(60),
            k.m.i32(61),
            k.m.i32(62),
            k.m.i32(64),
            k.m.i32(83),
            k.m.i32(139),
        );
        let mask1 = k.m.i8(1);
        let iu = k.m.undef(i32t);

        let r_deriv = k.m.call(entry, raw_fn, vec![k139, k0, k0, iu, mask1, k4]);
        let ex_deriv = k.m.extract(entry, r_deriv, 0);
        let r_samp = k.m.call(entry, raw_fn, vec![k139, k0, k4, iu, mask1, k4]);
        let ex_samp = k.m.extract(entry, r_samp, 0);
        let r_bias = k.m.call(entry, raw_fn, vec![k139, k0, k60, iu, mask1, k4]);
        let ex_bias = k.m.extract(entry, r_bias, 0);
        let r_cmp = k.m.call(entry, raw_fn, vec![k139, k0, k61, iu, mask1, k4]);
        let ex_cmp = k.m.extract(entry, r_cmp, 0);
        let r_lod = k.m.call(entry, raw_fn, vec![k139, k0, k62, iu, mask1, k4]);
        let ex_lod_f = k.m.extract(entry, r_lod, 0);
        let cast_lod_i = k.m.cast(entry, Cast::Bitcast, ex_lod_f, i32t);
        let cast_lod_f = k.m.cast(entry, Cast::SiToFp, cast_lod_i, f32t);
        let r_safe = k.m.call(entry, raw_fn, vec![k139, k0, k64, iu, mask1, k4]);
        let ex_safe = k.m.extract(entry, r_safe, 0);

        let cond_src = k.m.call(entry, k.reads, vec![k0, k1]);
        let c0 = k.m.cmp(entry, pred::EQ, cond_src, k0);
        let d1 = k.m.new_block();
        let d2 = k.m.new_block();
        let d3 = k.m.new_block();
        let d4 = k.m.new_block();
        k.m.terminate(entry, Term::CondBr(c0, br_deriv, d1));
        k.m.terminate(d1, Term::CondBr(c0, br_samp, d2));
        k.m.terminate(d2, Term::CondBr(c0, br_bias, d3));
        k.m.terminate(d3, Term::CondBr(c0, br_cmp, d4));
        k.m.terminate(d4, Term::CondBr(c0, br_lod, br_safe));

        let dv = k.m.call(br_deriv, deriv_fn, vec![k83, ex_deriv]);
        let dvi = k.m.cast(br_deriv, Cast::Bitcast, dv, i32t);
        k.m.call(br_deriv, k.writes, vec![dvi, k0]);
        k.m.terminate(br_deriv, Term::Br(merge));

        let sv = k.m.call(br_samp, samp_fn, vec![k60, k0, ex_samp]);
        let sv0 = k.m.extract(br_samp, sv, 0);
        let svi = k.m.cast(br_samp, Cast::Bitcast, sv0, i32t);
        k.m.call(br_samp, k.writes, vec![svi, k0]);
        k.m.terminate(br_samp, Term::Br(merge));

        let bv = k.m.call(br_bias, samp_bias_fn, vec![k61, k0, ex_bias]);
        let bv0 = k.m.extract(br_bias, bv, 0);
        let bvi = k.m.cast(br_bias, Cast::Bitcast, bv0, i32t);
        k.m.call(br_bias, k.writes, vec![bvi, k0]);
        k.m.terminate(br_bias, Term::Br(merge));

        let cv = k.m.call(br_cmp, samp_cmp_fn, vec![k64, k0, ex_cmp]);
        let cv0 = k.m.extract(br_cmp, cv, 0);
        let cvi = k.m.cast(br_cmp, Cast::Bitcast, cv0, i32t);
        k.m.call(br_cmp, k.writes, vec![cvi, k0]);
        k.m.terminate(br_cmp, Term::Br(merge));

        let lv = k.m.call(br_lod, calc_lod_fn, vec![k83, cast_lod_f]);
        let lvi = k.m.cast(br_lod, Cast::Bitcast, lv, i32t);
        k.m.call(br_lod, k.writes, vec![lvi, k0]);
        k.m.terminate(br_lod, Term::Br(merge));

        let sf = k.m.call(br_safe, samp_lvl_fn, vec![k62, k0, ex_safe]);
        let sf0 = k.m.extract(br_safe, sf, 0);
        let sfi = k.m.cast(br_safe, Cast::Bitcast, sf0, i32t);
        k.m.call(br_safe, k.writes, vec![sfi, k0]);
        k.m.terminate(br_safe, Term::Br(merge));

        k.m.terminate(merge, Term::Ret);

        k.m.sink();
        for blocked in [
            r_deriv, ex_deriv, r_samp, ex_samp, r_bias, ex_bias, r_cmp, ex_cmp, r_lod, ex_lod_f,
            cast_lod_i, cast_lod_f,
        ] {
            assert_eq!(home(&k.m, blocked), Some(entry), "quad-feeding op {blocked:?} must NOT sink");
        }
        assert_eq!(home(&k.m, r_safe), Some(br_safe), "sampleLevel rawBufferLoad may sink");
        assert_eq!(home(&k.m, ex_safe), Some(br_safe), "sampleLevel extract may sink");
        k.m.write();
    }

    #[test]
    fn u32_max_bound_and_even_low_bits_prove_bounds_and_alignment() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let ty0 = k.m.func_ty(i32t, vec![i32t]);
        let ty1 = k.m.func_ty(i32t, vec![i32t, i32t]);
        let ter_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        let flat_fn =
            k.m.function("dx.op.flattenedThreadIdInGroup.i32", ty0, Some(Attr::ReadNone), false);
        let lane_fn = k.m.function("dx.op.waveGetLaneIndex", ty0, Some(Attr::ReadOnly), false);
        let tid_fn = k.m.function("dx.op.threadIdInGroup.i32", ty1, Some(Attr::ReadNone), false);
        let ter_fn = k.m.function("dx.op.tertiary.i32", ter_ty, Some(Attr::ReadNone), false);

        let b = k.b;
        let (k0, k2, k4, k16, k52) = (k.m.i32(0), k.m.i32(2), k.m.i32(4), k.m.i32(16), k.m.i32(52));
        let (k95, k96, k111, knot3) = (k.m.i32(95), k.m.i32(96), k.m.i32(111), k.m.i32(!3));
        let flat = k.m.call(b, flat_fn, vec![k96]);
        let lane = k.m.call(b, lane_fn, vec![k111]);
        let tidz = k.m.call(b, tid_fn, vec![k95, k2]);
        assert_eq!(k.m.u32_max_bound(flat, 4), Some(1023));
        assert_eq!(k.m.u32_max_bound(lane, 4), Some(127));
        assert_eq!(k.m.u32_max_bound(tidz, 4), Some(63));

        let shifted = k.m.bin(b, Bin::Shl, lane, k4);
        assert_eq!(k.m.u32_max_bound(shifted, 4), Some(127 << 4));
        assert!(k.m.even_low_bits(shifted, 4) >= 4);
        let aligned = k.m.bin(b, Bin::Add, shifted, k16);
        assert!(k.m.even_low_bits(aligned, 4) >= 4);
        let masked_align = k.m.bin(b, Bin::And, aligned, knot3);
        assert!(k.m.even_low_bits(masked_align, 4) >= 4);

        let ubfe = k.m.call(b, ter_fn, vec![k52, k4, k0, flat]);
        assert_eq!(k.m.u32_max_bound(ubfe, 4), Some(15));
    }
}

#[cfg(test)]
mod cfg_phi_tests {
    use super::*;

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        then: usize,
        other: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            then,
            other,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn select_operands(m: &Module, v: V) -> Option<(V, V, V)> {
        let V::Inst(i) = v else { return None };
        match m.insts.get(i as usize)?.op {
            Op::Select(c, t, f) => Some((c, t, f)),
            _ => None,
        }
    }

    #[test]
    fn canonical_facts_propagate_flipped_comparisons() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
        } = diamond();
        // Entry branches on `x <u y`.
        // In `then`: `y >u x` is true, `y <=u x` is false.
        let flipped_true = m.cmp(then, pred::IUGT, y, x);
        let flipped_false = m.cmp(then, pred::IULE, y, x);
        let s1 = m.select(then, flipped_true, x, y);
        let s2 = m.select(then, flipped_false, x, y);
        m.call(then, writes, vec![s1, s2]);
        // In `other`: `y <=u x` is true, `y >u x` is false.
        let o1 = m.cmp(other, pred::IULE, y, x);
        let o2 = m.cmp(other, pred::IUGT, y, x);
        let s3 = m.select(other, o1, x, y);
        let s4 = m.select(other, o2, x, y);
        m.call(other, writes, vec![s3, s4]);
        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[x, y]]);
        m.write();
    }

    #[test]
    fn guarded_demand_unwraps_chains_conjunctions_and_bitcast_selects() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let r2 = m.call(b, reads, vec![z, k3]);
        let old1 = m.call(b, reads, vec![z, k4]);
        let old2 = m.call(b, reads, vec![z, k5]);
        let x1 = m.call(b, reads, vec![z, k6]);
        let x2 = m.call(b, reads, vec![z, k7]);

        let c0 = m.cmp(b, pred::NE, r0, z);
        let c1 = m.cmp(b, pred::NE, r1, z);
        let c2 = m.cmp(b, pred::NE, r2, z);
        let vcc = m.cmp(b, pred::IUGT, x1, x2);
        let g1 = m.bin(b, Bin::And, c0, c1);
        let g2_tail = m.bin(b, Bin::And, c1, c2);
        let g2 = m.bin(b, Bin::And, c0, g2_tail);

        let f1 = m.cast(b, Cast::Bitcast, x1, f32t);
        let f2 = m.cast(b, Cast::Bitcast, x2, f32t);
        let f1_i = m.cast(b, Cast::Bitcast, f1, i32t);
        let s1 = m.select(b, g1, f1_i, old1);

        let s1_f = m.cast(b, Cast::Bitcast, s1, f32t);
        let sum = m.bin(b, Bin::Add, s1_f, f2);
        let sum_i = m.cast(b, Cast::Bitcast, sum, i32t);
        let one_f_bits = m.i32(1.0f32.to_bits());
        let cnd = m.select(b, vcc, sum_i, one_f_bits);
        let cnd_f = m.cast(b, Cast::Bitcast, cnd, f32t);
        let prod = m.bin(b, Bin::Mul, cnd_f, f2);
        let prod_i = m.cast(b, Cast::Bitcast, prod, i32t);
        let out = m.select(b, g2, prod_i, old2);

        m.call(b, writes, vec![out, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .copied()
            .collect();
        let bitcasts = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(selects.len(), 2, "expected 2 selects, got {}", selects.len());
        assert!(
            selects.iter().any(|&i| m.insts[i as usize].ty == f32t),
            "bitcast(select(vcc, bitcast(sum), 0x3f800000)) should fold to f32 select"
        );
        assert_eq!(bitcasts, 3, "expected 3 bitcasts, got {bitcasts}");
        m.write();
    }

    #[test]
    fn guard_facts_keep_true_arm_guard_after_false_arm_use() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let a = m.call(b, reads, vec![z, k3]);
        let oa = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let y = m.call(b, reads, vec![z, k6]);
        let g0 = m.cmp(b, pred::NE, r0, z);
        let g1 = m.cmp(b, pred::NE, r1, z);
        let inner = m.select(b, g0, a, oa);
        let x = m.bin(b, Bin::Add, inner, k7);
        let s0 = m.select(b, g0, x, old);
        let s1 = m.select(b, g1, y, s0);
        m.call(b, writes, vec![s0, z]);
        m.call(b, writes, vec![s1, k1]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD);
        m.write();
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 2, "monotone demand must unwrap inner select, leaving 2");
        assert!(select_operands(&m, inner).is_some());
    }

    #[test]
    fn guarded_demand_negative_controls_preserve_traps_lanes_reads_and_narrowed_false_arm() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let wave_sum = m.function("dx.op.waveActiveAllOp.i32", fty, Some(Attr::NoUnwind), false);

        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let d = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g1 = m.cmp(b, pred::NE, r0, z);
        let c2 = m.cmp(b, pred::NE, r1, z);
        let g2 = m.bin(b, Bin::And, g1, c2);

        // 1. Trapping integer UDiv: must NOT unwrap guarded divisor.
        let safe_div = m.select(b, g1, d, k1);
        let q = m.bin(b, Bin::UDiv, r1, safe_div);
        let out_div = m.select(b, g1, q, old);

        // 2. Cross-lane wave op: must NOT unwrap operand under `g1`.
        let lane_in = m.select(b, g1, d, z);
        let wsum = m.call(b, wave_sum, vec![k1, lane_in]);
        let out_wave = m.select(b, g1, wsum, old);

        // 3. Memory read (`Effect::Reads`): must NOT unwrap address/index under `g1`.
        let safe_idx = m.select(b, g1, d, k2);
        let loaded = m.call(b, reads, vec![safe_idx, k1]);
        let out_load = m.select(b, g1, loaded, old);

        // 4. False arm of narrowed guard `g2 = g1 & c2`: `g2 == false` does NOT
        //    imply `g1 == false`.
        let outer_g1 = m.select(b, g1, d, old);
        let out_narrow_f = m.select(b, g2, r1, outer_g1);

        let s1 = m.bin(b, Bin::Add, out_div, out_wave);
        let s2 = m.bin(b, Bin::Add, out_load, out_narrow_f);
        let total = m.bin(b, Bin::Add, s1, s2);
        m.call(b, writes, vec![total, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 8, "all 8 negative-control selects must remain intact");
        m.write();
    }

    #[test]
    fn guarded_demand_crossing_max_set_stays_sound_and_conservative() {
        for true_arm in [true, false] {
            let Kit {
                mut m,
                b,
                reads,
                writes,
            } = kit();
            let z = m.i32(0);
            let preds: Vec<V> = (1..=10)
                .map(|k| {
                    let kk = m.i32(k);
                    let r = m.call(b, reads, vec![z, kk]);
                    m.cmp(b, pred::NE, r, z)
                })
                .collect();
            let (k20, k21, k22, k23) = (m.i32(20), m.i32(21), m.i32(22), m.i32(23));
            let a_hi = m.call(b, reads, vec![z, k20]);
            let b_hi = m.call(b, reads, vec![z, k21]);
            let c_hi = m.call(b, reads, vec![z, k22]);
            let d_hi = m.call(b, reads, vec![z, k23]);
            let olds: Vec<V> = (30..40)
                .map(|k| {
                    let kk = m.i32(k);
                    m.call(b, reads, vec![z, kk])
                })
                .collect();

            // `preds[0]` fits within `MAX_SET = 8`; `preds[9]` overflows it and must
            // be conservatively dropped rather than folded unsoundly.
            let inner_kept = if true_arm {
                m.select(b, preds[0], a_hi, b_hi)
            } else {
                m.select(b, preds[0], b_hi, a_hi)
            };
            let inner_overflow = if true_arm {
                m.select(b, preds[9], c_hi, d_hi)
            } else {
                m.select(b, preds[9], d_hi, c_hi)
            };
            let leaf = m.bin(b, Bin::Add, inner_kept, inner_overflow);

            let mut cur = leaf;
            for i in (0..10).rev() {
                cur = if true_arm {
                    m.select(b, preds[i], cur, olds[i])
                } else {
                    m.select(b, preds[i], olds[i], cur)
                };
            }
            m.call(b, writes, vec![cur, z]);
            m.terminate(b, Term::Ret);

            m.optimise(FOLD | REUSE | DEAD);
            let selects: Vec<V> = m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();
            assert_eq!(
                selects.len(),
                11,
                "true_arm={true_arm}: 10 outer selects + saturated inner_overflow must remain"
            );
            assert!(
                !selects.contains(&inner_kept),
                "true_arm={true_arm}: predicate within MAX_SET=8 must still unwrap"
            );
            assert!(
                selects.contains(&inner_overflow),
                "true_arm={true_arm}: predicate past MAX_SET=8 must stay conservatively guarded"
            );
            let V::Inst(leaf_id) = leaf else { panic!("leaf must be inst") };
            assert!(
                matches!(
                    m.insts[leaf_id as usize].op,
                    Op::Bin(Bin::Add, x, y) if x == a_hi && y == inner_overflow
                ),
                "true_arm={true_arm}: unwrapped arm must keep a_hi and preserve inner_overflow"
            );
            m.write();
        }
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let br_nan = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_nan), (k0, br_nzero), (next_idx, head)]);
        k.m.set_phi(
            f_phi,
            vec![(k_nan, br_nan), (k_nzero, br_nzero), (f_next_i, head)],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "NaN payload bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = s.m.i8(1);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut dxil).unwrap();
        }
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn simplify_cfg_collapses_nested_dead_diamonds_in_linear_rounds() {
        // Build N=200 nested empty dead diamonds:
        //   entry: CondBr(c, d[0], exit)
        //   d[i]:  CondBr(c, d[i+1], exit)  for i < N-1
        //   d[N-1]: CondBr(c, exit, exit)
        //   exit:  Ret
        // Without reverse-predecessor worklist propagation in Phase 3, this takes
        // Θ(N) outer rounds (Θ(N^2) total work); with it, all 200 levels collapse
        // in bounded rounds (<= 3).
        const N: usize = 200;
        let mut k = kit();
        let k0 = k.m.i32(0);
        let cond_val = k.m.call(k.b, k.reads, vec![k0]);
        let cond = k.m.cmp(k.b, pred::NE, cond_val, k0);
        let diamonds: Vec<usize> = (0..N).map(|_| k.m.new_block()).collect();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, diamonds[0], exit));
        for i in 0..(N - 1) {
            k.m.terminate(diamonds[i], Term::CondBr(cond, diamonds[i + 1], exit));
        }
        k.m.terminate(diamonds[N - 1], Term::CondBr(cond, exit, exit));
        k.m.terminate(exit, Term::Ret);

        let (changed, rounds) = k.m.simplify_cfg_inner(None);
        assert!(changed);
        assert!(
            rounds <= 3,
            "nested N={N} dead diamonds should collapse in <= 3 rounds, took {rounds}"
        );
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
    }

    #[test]
    fn simplify_cfg_collapses_splitter_connected_nested_dead_diamonds_in_linear_rounds() {
        // Build N=200 nested dead diamonds separated by empty unconditional splitters
        // where every C_{i+1} has 2 predecessors (blocking Step 2 coalescing):
        //   entry:  CondBr(c, t[0], u[0])
        //   t[i]:   Br(c_blk[i])
        //   u[i]:   Br(c_blk[i])
        //   c_blk[i]: CondBr(c, t[i+1], u[i+1])  for i < N-1
        //   c_blk[N-1]: CondBr(c, exit, exit)
        //   exit:   Ret
        const N: usize = 200;
        let mut k = kit();
        let k0 = k.m.i32(0);
        let cond_val = k.m.call(k.b, k.reads, vec![k0]);
        let cond = k.m.cmp(k.b, pred::NE, cond_val, k0);
        let mut t = Vec::with_capacity(N);
        let mut u = Vec::with_capacity(N);
        let mut c_blk = Vec::with_capacity(N);
        for _ in 0..N {
            t.push(k.m.new_block());
            u.push(k.m.new_block());
            c_blk.push(k.m.new_block());
        }
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, t[0], u[0]));
        for i in 0..N {
            k.m.terminate(t[i], Term::Br(c_blk[i]));
            k.m.terminate(u[i], Term::Br(c_blk[i]));
            if i + 1 < N {
                k.m.terminate(c_blk[i], Term::CondBr(cond, t[i + 1], u[i + 1]));
            } else {
                k.m.terminate(c_blk[i], Term::CondBr(cond, exit, exit));
            }
        }
        k.m.terminate(exit, Term::Ret);

        let (changed, rounds) = k.m.simplify_cfg_inner(None);
        assert!(changed);
        assert!(
            rounds <= 3,
            "splitter-connected N={N} nested dead diamonds should collapse in <= 3 rounds, took {rounds}"
        );
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
    }
}
