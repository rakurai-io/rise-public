//! Hot traders' margin state read straight from the Global Trader Index
//! (GTI) and Active Trader Buffer (ATB) account bytes, for callers that read
//! it on every write (a market data server's book feed).
//!
//! While a trader is hot, its live collateral, positions and spot balances
//! are in the GTI/ATB trees and its trader account is not updated
//! ([`crate::trader::read_hot_margin_state`]). That function decodes both
//! trees through the validated views, which check every node and scan all of
//! the ATB once per maker: about 170 µs per write on mainnet (GTI 179
//! traders, ATB 870 entries). This module reads only the nodes on the path to
//! one trader:
//!
//! - **GTI:** a binary-search descent by trader key, O(log n);
//! - **ATB:** a descent to the trader's first entry (its entries are
//!   contiguous: keys order by trader node, then asset), then in-order
//!   successors while the trader node matches, O(log n + k).
//!
//! **Untrusted bytes, no full validation.** Every node read is bounds-checked
//! (pointer 0 is null; a pointer at or past the allocator's `bump_index`, or
//! outside its arena, is an error). Each walk has a step limit (the tree's
//! declared size), so a corrupted tree can't loop. Keys met along a walk
//! must be in order, and the trader node an ATB entry names must be the one
//! looked up. A tree corrupted off our path is not detected, as it isn't
//! read. No panics, no allocation; buffers may be unaligned (Geyser bytes).
//!
//! Results equal [`crate::trader::read_hot_margin_state`] on valid trees
//! (tested against it on hand-built and recorded mainnet arenas).

use core::cmp::Ordering;

use crate::common::PhoenixAccountDecodeError;
use crate::discriminants::PhoenixAccount;
use crate::margin_risk::{RiskInputs, position_collateral, spot_collateral};
use crate::multi_arena::MultiArenaHeader;
use crate::trader::{NATIVE_SOL_ASSET_INDEX, TraderMarginState};

/// Header account prefix (multi-arena header, superblock, root, padding);
/// nodes follow it (`multi_arena_tree.rs`).
const HEADER_LEN: usize = 96;
/// Overflow arena account prefix; nodes follow it.
const ARENA_HEADER_LEN: usize = 32;
/// Root node pointer in the header account.
const ROOT_AT: usize = 80;
/// left, right, parent, color.
const REGISTERS_LEN: usize = 16;
const GTI_KEY_LEN: usize = 32;
/// `TraderState`.
const GTI_VALUE_LEN: usize = 16;
/// `TraderPositionId`: trader node (u32), asset id (u32).
const ATB_KEY_LEN: usize = 8;
const ATB_VALUE_LEN: usize = 64;

fn invalid(account: &'static str, reason: &'static str) -> PhoenixAccountDecodeError {
    PhoenixAccountDecodeError::InvalidData { account, reason }
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn i64_at(b: &[u8], at: usize) -> Option<i64> {
    let s = b.get(at..at + 8)?;
    let mut a = [0u8; 8];
    a.copy_from_slice(s);
    Some(i64::from_le_bytes(a))
}

/// One node: its registers and key + value bytes.
struct Node<'a> {
    left: u32,
    right: u32,
    parent: u32,
    /// Key then value.
    body: &'a [u8],
}

/// A tree's arenas, opened without walking it.
struct Tree<'a, B> {
    account: &'static str,
    buffers: &'a [B],
    node_len: usize,
    per_arena: u32,
    bump_index: u32,
    root: u32,
    /// Live nodes: the step limit of a walk.
    size: u32,
}

impl<'a, B: AsRef<[u8]>> Tree<'a, B> {
    /// Checks the header and that `buffers` are its arenas, in order.
    fn open(
        buffers: &'a [B],
        header: PhoenixAccount,
        arena: PhoenixAccount,
        key_len: usize,
        value_len: usize,
    ) -> Result<Self, PhoenixAccountDecodeError> {
        let account = header.account_name();
        let first = buffers
            .first()
            .ok_or_else(|| invalid(account, "missing header account"))?
            .as_ref();
        let h = MultiArenaHeader::try_from_account_bytes(account, first, header.discriminant())?;
        let block = h.superblock();
        if block.num_nodes_per_arena() == 0 || usize::from(block.num_arenas()) != buffers.len() {
            return Err(invalid(account, "arena accounts do not match the superblock"));
        }
        if first.len() < HEADER_LEN {
            return Err(invalid(account, "header account too short"));
        }
        for (i, b) in buffers.iter().enumerate().skip(1) {
            let b = b.as_ref();
            let disc = arena.discriminant();
            if b.len() < ARENA_HEADER_LEN
                || b[..8] != disc
                || usize::from(u16::from_le_bytes([b[8], b[9]])) != i
            {
                return Err(invalid(account, "arena accounts are missing or out of order"));
            }
        }
        Ok(Tree {
            account,
            buffers,
            node_len: REGISTERS_LEN + key_len + value_len,
            per_arena: block.num_nodes_per_arena(),
            bump_index: block.bump_index(),
            root: u32_at(first, ROOT_AT).unwrap_or(0),
            size: block.size(),
        })
    }

    /// Node `index` (1-based), bounds-checked.
    fn node(&self, index: u32) -> Result<Node<'a>, PhoenixAccountDecodeError> {
        let bad = || invalid(self.account, "tree pointer is out of bounds");
        if index == 0 || index >= self.bump_index {
            return Err(bad());
        }
        let page = index - 1;
        let arena = (page / self.per_arena) as usize;
        let skip = if arena == 0 { HEADER_LEN } else { ARENA_HEADER_LEN };
        let at = skip + (page % self.per_arena) as usize * self.node_len;
        let bytes = self
            .buffers
            .get(arena)
            .and_then(|b| b.as_ref().get(at..at + self.node_len))
            .ok_or_else(bad)?;
        let reg = |i| u32_at(bytes, i).unwrap_or(0);
        Ok(Node {
            left: reg(0),
            right: reg(4),
            parent: reg(8),
            body: &bytes[REGISTERS_LEN..],
        })
    }

    /// Step limit for one walk.
    fn limit(&self) -> u32 {
        self.size.saturating_add(1)
    }

    fn too_long(&self) -> PhoenixAccountDecodeError {
        invalid(self.account, "tree walk exceeds the declared size")
    }

    /// The first node whose key is `>= target` (`cmp(key)` orders the node's
    /// key against the target), or 0.
    fn lower_bound(
        &self,
        cmp: impl Fn(&[u8]) -> Ordering,
    ) -> Result<u32, PhoenixAccountDecodeError> {
        let (mut cur, mut found, mut steps) = (self.root, 0, 0);
        while cur != 0 {
            steps += 1;
            if steps > self.limit() {
                return Err(self.too_long());
            }
            let n = self.node(cur)?;
            if cmp(n.body) == Ordering::Less {
                cur = n.right;
            } else {
                found = cur;
                cur = n.left;
            }
        }
        Ok(found)
    }

    /// The in-order successor of `index` (0 at the end). `steps` counts
    /// every node visited by the walk.
    fn successor(&self, index: u32, steps: &mut u32) -> Result<u32, PhoenixAccountDecodeError> {
        let step = |s: &mut u32| {
            *s += 1;
            if *s > self.limit().saturating_mul(3) {
                Err(self.too_long())
            } else {
                Ok(())
            }
        };
        let n = self.node(index)?;
        if n.right != 0 {
            let mut cur = n.right;
            loop {
                step(steps)?;
                let c = self.node(cur)?;
                if c.left == 0 {
                    return Ok(cur);
                }
                cur = c.left;
            }
        }
        let (mut child, mut parent) = (index, n.parent);
        while parent != 0 {
            step(steps)?;
            let p = self.node(parent)?;
            if p.right != child {
                return Ok(parent);
            }
            child = parent;
            parent = p.parent;
        }
        Ok(0)
    }
}

/// A trader's GTI node and quote collateral, or `None` (not hot).
fn gti_lookup<B: AsRef<[u8]>>(
    gti: &[B],
    trader: &[u8; 32],
) -> Result<Option<(u32, i64)>, PhoenixAccountDecodeError> {
    let t = Tree::open(
        gti,
        PhoenixAccount::GlobalTraderIndexHeader,
        PhoenixAccount::GlobalTraderIndexArenaHeader,
        GTI_KEY_LEN,
        GTI_VALUE_LEN,
    )?;
    let found = t.lower_bound(|body| body[..GTI_KEY_LEN].cmp(&trader[..]))?;
    if found == 0 {
        return Ok(None);
    }
    let n = t.node(found)?;
    if n.body[..GTI_KEY_LEN] != trader[..] {
        return Ok(None);
    }
    let collateral = i64_at(n.body, GTI_KEY_LEN).ok_or_else(|| invalid(t.account, "short value"))?;
    Ok(Some((found, collateral)))
}

/// A hot trader's margin state from the GTI and ATB account bytes (each in
/// arena order, header first); `Ok(None)` when the trader is not in the GTI
/// (cold: read its trader account). Same result as
/// [`crate::trader::read_hot_margin_state`], without decoding the trees:
/// see the module docs.
pub fn hot_margin_state<B: AsRef<[u8]>>(
    gti: &[B],
    atb: &[B],
    trader: [u8; 32],
    asset_id: u64,
    inputs: &RiskInputs,
) -> Result<Option<TraderMarginState>, PhoenixAccountDecodeError> {
    let Some((node, collateral)) = gti_lookup(gti, &trader)? else {
        return Ok(None);
    };
    let t = Tree::open(
        atb,
        PhoenixAccount::ActiveTraderBufferHeader,
        PhoenixAccount::ActiveTraderBufferArenaHeader,
        ATB_KEY_LEN,
        ATB_VALUE_LEN,
    )?;
    let key = |body: &[u8]| -> (u32, u32) {
        (u32_at(body, 0).unwrap_or(0), u32_at(body, 4).unwrap_or(0))
    };
    let mut cur = t.lower_bound(|body| key(body).cmp(&(node, 0)))?;
    let mut total = i128::from(collateral);
    let mut position = 0;
    let (mut steps, mut last): (u32, Option<(u32, u32)>) = (0, None);
    while cur != 0 {
        let n = t.node(cur)?;
        let k = key(n.body);
        if k.0 != node {
            break;
        }
        if last.is_some_and(|l| l >= k) {
            return Err(invalid(t.account, "tree keys are not strictly ordered"));
        }
        last = Some(k);
        let v = &n.body[ATB_KEY_LEN..];
        let asset = k.1;
        if asset < 0xFF00_0000 {
            // A perp position (`TraderPositionId::is_position`).
            let risk = inputs.asset(u64::from(asset)).ok_or_else(|| {
                invalid(t.account, "position in an asset missing from the perp asset map")
            })?;
            let field = |at| i64_at(v, at).ok_or_else(|| invalid(t.account, "short value"));
            let (base, quote, funding) = (field(0)?, field(8)?, field(16)?);
            total += position_collateral(risk, base, quote, funding);
            if u64::from(asset) == asset_id {
                position = base;
            }
        } else if asset == NATIVE_SOL_ASSET_INDEX || asset & 0xFFFF_0000 == 0xFFFE_0000 {
            // Spot collateral: balance first (`ActiveTraderBuffer::spot_collateral`).
            if let Some(valuation) = inputs.spot(asset) {
                let balance = i64_at(v, 0).ok_or_else(|| invalid(t.account, "short value"))? as u64;
                total += spot_collateral(valuation, balance);
            }
        }
        cur = t.successor(cur, &mut steps)?;
    }
    Ok(Some(TraderMarginState {
        effective_collateral: total,
        position,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::active_trader_buffer::ActiveTraderBuffer;
    use crate::global_trader_index::GlobalTraderIndex;
    use crate::margin_risk::{AssetRisk, SpotRisk};
    use crate::trader::{LOCKED_DEPOSIT_ASSET_INDEX, read_hot_margin_state};
    use phoenix_rise_math::{BaseLots, BasisPoints, Constant, LeverageTier, LeverageTiers};

    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// A multi-arena tree holding `entries` (sorted by key), balanced, with
    /// `per_arena` nodes per arena: header account first, then overflow
    /// arenas. Node indices are given in key order, so every arena is used.
    fn tree(
        header: PhoenixAccount,
        arena: PhoenixAccount,
        per_arena: u32,
        entries: &[(Vec<u8>, Vec<u8>)],
    ) -> Vec<Vec<u8>> {
        let n = entries.len() as u32;
        let node_len = REGISTERS_LEN + entries[0].0.len() + entries[0].1.len();
        let arenas = n.div_ceil(per_arena).max(1);
        let mut bufs: Vec<Vec<u8>> = (0..arenas)
            .map(|a| {
                let nodes = (n - a * per_arena).min(per_arena) as usize;
                let skip = if a == 0 { HEADER_LEN } else { ARENA_HEADER_LEN };
                let mut b = vec![0u8; skip + nodes * node_len];
                if a == 0 {
                    b[..8].copy_from_slice(&header.discriminant());
                } else {
                    b[..8].copy_from_slice(&arena.discriminant());
                    b[8..10].copy_from_slice(&(a as u16).to_le_bytes());
                }
                b
            })
            .collect();
        put32(&mut bufs[0], 48, n);
        bufs[0][52..54].copy_from_slice(&(arenas as u16).to_le_bytes());
        bufs[0][54..56].copy_from_slice(&(arenas as u16).to_le_bytes());
        put32(&mut bufs[0], 56, per_arena);
        put32(&mut bufs[0], 60, n + 1);
        put32(&mut bufs[0], 64, n + 1);
        // Balanced BST over indices 1..=n (index i holds entries[i - 1]).
        fn build(lo: u32, hi: u32, parent: u32, links: &mut Vec<(u32, u32, u32)>) -> u32 {
            if lo > hi {
                return 0;
            }
            let mid = (lo + hi) / 2;
            let left = if mid > lo { build(lo, mid - 1, mid, links) } else { 0 };
            let right = build(mid + 1, hi, mid, links);
            links[mid as usize] = (left, right, parent);
            mid
        }
        let mut links = vec![(0, 0, 0); n as usize + 1];
        let root = build(1, n, 0, &mut links);
        put32(&mut bufs[0], ROOT_AT, root);
        for i in 1..=n {
            let page = i - 1;
            let a = (page / per_arena) as usize;
            let skip = if a == 0 { HEADER_LEN } else { ARENA_HEADER_LEN };
            let at = skip + (page % per_arena) as usize * node_len;
            let (l, r, p) = links[i as usize];
            let b = &mut bufs[a];
            put32(b, at, l);
            put32(b, at + 4, r);
            put32(b, at + 8, p);
            let (k, v) = &entries[page as usize];
            b[at + 16..at + 16 + k.len()].copy_from_slice(k);
            b[at + 16 + k.len()..at + node_len].copy_from_slice(v);
        }
        bufs
    }

    fn atb_key(trader: u32, asset: u32) -> Vec<u8> {
        [trader.to_le_bytes(), asset.to_le_bytes()].concat()
    }

    fn atb_value(a: i64, b: i64, c: i64) -> Vec<u8> {
        let mut v = vec![0u8; ATB_VALUE_LEN];
        v[..8].copy_from_slice(&a.to_le_bytes());
        v[8..16].copy_from_slice(&b.to_le_bytes());
        v[16..24].copy_from_slice(&c.to_le_bytes());
        v
    }

    fn inputs(assets: &[u32]) -> RiskInputs {
        let tier = LeverageTier {
            upper_bound_size: BaseLots::new(1_000),
            max_leverage: Constant::new(10),
            limit_order_risk_factor: BasisPoints::new(10_000),
        };
        let risk = |asset_id| AssetRisk {
            asset_id,
            mark_price_ticks: 3,
            tick_size: 1,
            base_lot_decimals: 0,
            upnl_risk_factor_bps: 5_000,
            cumulative_funding_rate: 11,
            leverage_tiers: LeverageTiers::new_unchecked([tier; 4]),
        };
        let spot = |asset_index, price| SpotRisk {
            asset_index,
            price_per_base_lot: price,
            native_units_per_base_lot: 1,
            max_global_balance: 10_000,
            min_margin_discount_bps: 100,
            max_margin_discount_bps: 2_000,
        };
        RiskInputs::from_parts(
            assets.iter().map(|&a| risk(a)).collect(),
            vec![spot(NATIVE_SOL_ASSET_INDEX, 10), spot(0xFFFE_0002, 4)],
        )
    }

    /// 7 hot traders over 3 GTI arenas, 4 with ATB entries over 5 ATB
    /// arenas (positions, SPL and SOL collateral, a locked deposit, a
    /// reserved entry): every trader's state equals the validated path's,
    /// on unaligned buffers. Plus a cold trader.
    /// GTI arenas, ATB arenas, the hot traders' keys.
    type Fixture = (Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<[u8; 32]>);

    fn fixture() -> Fixture {
        let keys: Vec<[u8; 32]> = (1..=7u8).map(|i| [i * 30; 32]).collect();
        let gti: Vec<(Vec<u8>, Vec<u8>)> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let mut v = vec![0u8; GTI_VALUE_LEN];
                v[..8].copy_from_slice(&(1_000 * (i as i64 + 1)).to_le_bytes());
                (k.to_vec(), v)
            })
            .collect();
        // Node indices follow key order: trader keys[i] is node i + 1.
        let mut atb = vec![
            (atb_key(1, 42), atb_value(-5, 30, 11)),
            (atb_key(1, 43), atb_value(7, -10, 2)),
            (atb_key(1, 0xFF00_0001), atb_value(99, 99, 99)),
            (atb_key(1, 0xFFFE_0002), atb_value(500, 0, 0)),
            (atb_key(1, NATIVE_SOL_ASSET_INDEX), atb_value(300, 0, 0)),
            (atb_key(1, LOCKED_DEPOSIT_ASSET_INDEX), atb_value(50, 0, 0)),
            (atb_key(3, 42), atb_value(12, -40, 0)),
            (atb_key(4, 43), atb_value(-1, 4, 11)),
            (atb_key(4, NATIVE_SOL_ASSET_INDEX), atb_value(9_999, 0, 0)),
            (atb_key(6, 42), atb_value(1, -3, 5)),
        ];
        // The ATB orders by (trader node, asset id) as numbers, not bytes.
        atb.sort_by_key(|(k, _)| {
            (
                u32::from_le_bytes([k[0], k[1], k[2], k[3]]),
                u32::from_le_bytes([k[4], k[5], k[6], k[7]]),
            )
        });
        let gti = tree(
            PhoenixAccount::GlobalTraderIndexHeader,
            PhoenixAccount::GlobalTraderIndexArenaHeader,
            3,
            &gti,
        );
        let atb = tree(
            PhoenixAccount::ActiveTraderBufferHeader,
            PhoenixAccount::ActiveTraderBufferArenaHeader,
            2,
            &atb,
        );
        (gti, atb, keys)
    }

    fn unaligned(bufs: &[Vec<u8>]) -> Vec<Vec<u8>> {
        bufs.iter()
            .map(|b| {
                let mut v = vec![0u8; b.len() + 1];
                v[1..].copy_from_slice(b);
                v
            })
            .collect()
    }

    #[test]
    fn equals_the_validated_path_for_every_trader() {
        let (gti, atb, keys) = fixture();
        let (gs, as_) = (unaligned(&gti), unaligned(&atb));
        let g: Vec<&[u8]> = gs.iter().map(|b| &b[1..]).collect();
        let a: Vec<&[u8]> = as_.iter().map(|b| &b[1..]).collect();
        let gv = GlobalTraderIndex::try_from_account_buffers(g.iter().copied()).unwrap();
        let av = ActiveTraderBuffer::try_from_account_buffers(a.iter().copied()).unwrap();
        let inputs = inputs(&[42, 43]);
        let mut cold = keys.clone();
        cold.push([255; 32]);
        cold.push([0; 32]);
        for k in cold {
            for asset in [42, 43, 7] {
                let fast = hot_margin_state(&g, &a, k, asset, &inputs).unwrap();
                let slow = read_hot_margin_state(&gv, &av, k, asset, &inputs).unwrap();
                assert_eq!(fast, slow, "trader {:?} asset {asset}", k[0]);
            }
        }
        // Sanity: trader 1 holds both positions and both spot balances.
        let s = hot_margin_state(&g, &a, keys[0], 42, &inputs).unwrap().unwrap();
        assert_eq!(s.position, -5);
        assert!(hot_margin_state(&g, &a, [255; 32], 42, &inputs).unwrap().is_none());
        // An unknown perp asset is an error, as in the validated path.
        assert!(hot_margin_state(&g, &a, keys[0], 42, &super::tests::inputs(&[42])).is_err());
    }

    #[test]
    fn corrupt_trees_are_errors_not_loops_or_panics() {
        let (gti, atb, keys) = fixture();
        let inputs = inputs(&[42, 43]);
        // ATB: the first node's left pointer at the root (a cycle).
        let mut cyc = atb.clone();
        let root = u32::from_le_bytes(cyc[0][ROOT_AT..ROOT_AT + 4].try_into().unwrap());
        let node_len = REGISTERS_LEN + ATB_KEY_LEN + ATB_VALUE_LEN;
        for i in 0..2 {
            let at = HEADER_LEN + i * node_len;
            put32(&mut cyc[0], at, root);
            put32(&mut cyc[0], at + 4, root);
        }
        let r = hot_margin_state(&gti, &cyc, keys[0], 42, &inputs);
        assert!(r.is_err(), "{r:?}");
        // GTI: a pointer past the allocator's bump index.
        let mut oob = gti.clone();
        put32(&mut oob[0], ROOT_AT, 1_000);
        assert!(hot_margin_state(&oob, &atb, keys[0], 42, &inputs).is_err());
        // Missing or reordered arena accounts.
        assert!(hot_margin_state(&gti[..1], &atb, keys[0], 42, &inputs).is_err());
        let mut swapped = atb.clone();
        swapped.swap(1, 2);
        assert!(hot_margin_state(&gti, &swapped, keys[0], 42, &inputs).is_err());
        // Truncated arena.
        let mut short = atb.clone();
        let len = short[1].len();
        short[1].truncate(len - 10);
        let _ = hot_margin_state(&gti, &short, keys[0], 42, &inputs);
        // Garbage of every length never panics.
        for len in 0..200 {
            let junk = vec![0xAB; len];
            let _ = hot_margin_state(&[junk.as_slice()], &[junk.as_slice()], keys[0], 42, &inputs);
        }
    }
}
