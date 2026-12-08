//! L2 orderbook aggregation from on-chain FIFO limit orders and spline liquidity.
//!
//! Phoenix stores resting limit orders in the orderbook account and market-maker
//! spline liquidity in a separate spline collection account. This module merges
//! both sources into a flat price-level book, following the rules Phoenix uses
//! for its own live L2 view:
//!
//! 1. **FIFO orders** are kept unless expired: `last_valid_slot` is 0 / unset,
//!    or `>= current_slot`
//!    (<https://docs.phoenix.trade/phoenix/matching-engine/fifo-order-book#expiry-and-live-l2-views>).
//! 2. **Spline ladders.** For every enabled spline and side, each active region
//!    gives one level per tick from `start_offset + base_width` up to, but not
//!    including, `end_offset + base_width`, `density` lots each. `filled_size`
//!    is taken off starting at the region's first tick
//!    (<https://docs.phoenix.trade/phoenix/matching-engine/spline-liquidity#how-spline-levels-become-visible>).
//!    This mirrors Phoenix's own `liquidity_levels_from_regions`
//!    (`owned/internal.rs`), which is private.
//!
//!    **Risk capacity.** Each spline side can be capped
//!    ([`build_orderbook_levels_with_capacity`]): the ladder stops once the
//!    side's capacity is shown, nearest-to-mid ticks first, as Phoenix's
//!    function does (<https://docs.phoenix.trade/phoenix/matching-engine/spline-liquidity#risk-caps>).
//!    The same capacity is a risk counter for step 3: every lot a spline takes
//!    from FIFO (visible or hidden) uses it up, and afterwards the shown size
//!    is trimmed to what is left, again nearest-to-mid first.
//! 3. **Splines match FIFO first.** A spline tick that crosses the FIFO book
//!    (bid >= best FIFO ask, or ask <= best FIFO bid) takes FIFO liquidity,
//!    best spline price first (ties: spline index order), best FIFO price first.
//!    At each tick it uses its visible size, then the region's hidden take size,
//!    then moves to its next tick. FIFO sizes are reduced by what was taken
//!    (<https://docs.phoenix.trade/phoenix/matching-engine/spline-liquidity#hidden-take-size>).
//! 4. **Spline-vs-spline slide.** If the remaining best spline bid >= best
//!    spline ask, a two-pointer walk finds the slide pair `(slide_bid,
//!    slide_ask)`; spline bids above `slide_bid` move to it and spline asks
//!    below `slide_ask` move to it, keeping their sizes
//!    (<https://docs.phoenix.trade/phoenix/matching-engine/spline-liquidity#uncrossing-and-slide-prices>).
//! 5. **Merge.** Spline levels are added to the FIFO book, dropping any spline
//!    bid >= the best FIFO ask and any spline ask <= the best FIFO bid.
//!
//! The caller computes the capacities (it needs each maker's trader account);
//! [`build_orderbook_levels`] and [`build_l2_orderbook`] apply none. Not
//! applied: the execution price band (commodity markets only). The book is
//! evaluated at the `current_slot` the caller passes; spline regions and FIFO
//! orders can expire later without any account write.

use std::collections::BTreeMap;

use phoenix_rise_math::{BaseLots, MarketCalculator, QuoteLotsPerBaseLotPerTick, Ticks};

use crate::orderbook::Orderbook;
use crate::spline_collection::{SplineCollection, TickRegion};

/// Which of the module's rules a build applies. [`Default`] is the documented
/// algorithm (every step); the other settings exist to compare against
/// Phoenix's live book where it seems to differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L2Rules {
    /// Step 3: a spline crossing the FIFO book takes FIFO liquidity. When
    /// false the FIFO book is left as it is and crossing spline levels are
    /// only slid (step 4) and dropped (step 5): what Phoenix's live L2 view
    /// showed on SOL on 2026-12-04, contrary to its docs.
    pub splines_take_fifo: bool,
}

impl Default for L2Rules {
    fn default() -> Self {
        Self { splines_take_fifo: true }
    }
}

/// Raw aggregated price levels keyed by tick, valued by base lots.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct L2LevelMaps {
    pub bids: BTreeMap<u64, u64>,
    pub asks: BTreeMap<u64, u64>,
}

/// A single aggregated price level in an L2 orderbook.
#[derive(Debug, Clone, PartialEq)]
pub struct L2BookLevel {
    pub price_usd: f64,
    pub price_ticks: u64,
    pub quantity_base_lots: u64,
    pub quantity_base_units: f64,
}

/// Aggregated L2 orderbook built from on-chain account views.
#[derive(Debug, Clone, PartialEq)]
pub struct L2Book {
    pub bids: Vec<L2BookLevel>,
    pub asks: Vec<L2BookLevel>,
}

/// Builds a [`MarketCalculator`] for converting ticks and base lots.
pub fn market_calculator(
    base_lot_decimals: i8,
    tick_size: QuoteLotsPerBaseLotPerTick,
) -> MarketCalculator {
    MarketCalculator::new(base_lot_decimals, tick_size)
}

/// Builds the L2 level maps from the zero-copy account views, evaluated at
/// `current_slot` (see the module docs for the rules).
pub fn build_l2_orderbook(
    orderbook: &Orderbook<'_>,
    splines: Option<&SplineCollection<'_>>,
    current_slot: u64,
) -> L2LevelMaps {
    let mut fifo_bids = BTreeMap::new();
    let mut fifo_asks = BTreeMap::new();
    for order in orderbook.bids_tree.iter() {
        add_fifo_order(
            &mut fifo_bids,
            order.price_in_ticks().as_inner(),
            order.num_base_lots_remaining().as_inner(),
            order.order().last_valid_slot(),
            current_slot,
        );
    }
    for order in orderbook.asks_tree.iter() {
        add_fifo_order(
            &mut fifo_asks,
            order.price_in_ticks().as_inner(),
            order.num_base_lots_remaining().as_inner(),
            order.order().last_valid_slot(),
            current_slot,
        );
    }

    let mut ladders = Vec::new();
    if let Some(collection) = splines {
        for spline in collection.iter().flatten() {
            if !spline.is_enabled() {
                continue;
            }
            let user_update_slot = spline.user_update_slot();
            let params =
                |r: &TickRegion| RegionParams::from_borrowed(r, current_slot, user_update_slot);
            ladders.push(SplineLadder::build(
                spline.mid_price().as_inner(),
                spline.bid_base_width().as_inner(),
                spline.ask_base_width().as_inner(),
                spline.active_bid_regions().iter().map(params),
                spline.active_ask_regions().iter().map(params),
                (UNLIMITED, UNLIMITED),
            ));
        }
    }

    build_levels(fifo_bids, fifo_asks, ladders, L2Rules::default())
}

/// Builds the L2 level maps from the owned account views, evaluated at
/// `current_slot` (see the module docs for the rules), with no risk caps.
#[cfg(feature = "serde")]
pub fn build_orderbook_levels(
    orderbook: &crate::owned::Orderbook,
    splines: Option<&crate::owned::SplineCollection>,
    current_slot: u64,
) -> L2LevelMaps {
    build_orderbook_levels_with_capacity(orderbook, splines, current_slot, |_| {
        crate::owned::SplineRiskCapacity::unlimited()
    })
}

/// [`build_orderbook_levels`] with a risk capacity per enabled spline, from
/// `capacity` (called once per enabled spline, in collection order). For the
/// position cap use [`crate::owned::Spline::position_limit_capacity`] with the
/// maker's current position in this market.
#[cfg(feature = "serde")]
pub fn build_orderbook_levels_with_capacity(
    orderbook: &crate::owned::Orderbook,
    splines: Option<&crate::owned::SplineCollection>,
    current_slot: u64,
    capacity: impl FnMut(&crate::owned::Spline) -> crate::owned::SplineRiskCapacity,
) -> L2LevelMaps {
    build_orderbook_levels_with_rules(orderbook, splines, current_slot, L2Rules::default(), capacity)
}

/// [`build_orderbook_levels_with_capacity`] with a choice of rules
/// ([`L2Rules`]).
#[cfg(feature = "serde")]
pub fn build_orderbook_levels_with_rules(
    orderbook: &crate::owned::Orderbook,
    splines: Option<&crate::owned::SplineCollection>,
    current_slot: u64,
    rules: L2Rules,
    mut capacity: impl FnMut(&crate::owned::Spline) -> crate::owned::SplineRiskCapacity,
) -> L2LevelMaps {
    let mut fifo_bids = BTreeMap::new();
    let mut fifo_asks = BTreeMap::new();
    for entry in &orderbook.bids {
        add_fifo_order(
            &mut fifo_bids,
            entry.order_id.price_in_ticks.as_inner(),
            entry.order.num_base_lots_remaining,
            entry.order.last_valid_slot,
            current_slot,
        );
    }
    for entry in &orderbook.asks {
        add_fifo_order(
            &mut fifo_asks,
            entry.order_id.price_in_ticks.as_inner(),
            entry.order.num_base_lots_remaining,
            entry.order.last_valid_slot,
            current_slot,
        );
    }

    let mut ladders = Vec::new();
    if let Some(collection) = splines {
        for spline in collection.enabled_splines() {
            let user_update_slot = spline.user_update_slot;
            let params = |r: &crate::owned::TickRegion| {
                RegionParams::from_owned(r, current_slot, user_update_slot)
            };
            let cap = capacity(spline);
            ladders.push(SplineLadder::build(
                spline.mid_price.as_inner(),
                spline.bid_base_width.as_inner(),
                spline.ask_base_width.as_inner(),
                spline.active_bid_regions().iter().map(params),
                spline.active_ask_regions().iter().map(params),
                (cap.max_bid_lots.as_inner(), cap.max_ask_lots.as_inner()),
            ));
        }
    }

    build_levels(fifo_bids, fifo_asks, ladders, rules)
}

impl L2LevelMaps {
    /// Converts raw tick/lot level maps into an [`L2Book`] with USD prices and base units.
    pub fn to_l2_book(&self, calc: &MarketCalculator) -> L2Book {
        L2Book {
            bids: levels_to_vec(&self.bids, calc, true),
            asks: levels_to_vec(&self.asks, calc, false),
        }
    }
}

/// Adds one FIFO order unless it has expired. An order is live while its
/// `last_valid_slot` is unset (or 0) or `>= current_slot`.
fn add_fifo_order(
    levels: &mut BTreeMap<u64, u64>,
    price_ticks: u64,
    lots: u64,
    last_valid_slot: Option<u64>,
    current_slot: u64,
) {
    let live = match last_valid_slot {
        None | Some(0) => true,
        Some(slot) => slot >= current_slot,
    };
    if live && lots > 0 {
        *levels.entry(price_ticks).or_insert(0) += lots;
    }
}

/// The parts of a spline region the ladder needs, read from either the
/// borrowed or the owned view so both builders share one implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RegionParams {
    /// `user_update_slot + lifespan >= current_slot` and not fully filled.
    active: bool,
    start_offset: u64,
    end_offset: u64,
    density: u64,
    top_level_hidden_take_size: u64,
    hidden_filled_size: u64,
    total_size: u64,
    filled_size: u64,
}

impl RegionParams {
    fn from_borrowed(region: &TickRegion, current_slot: u64, user_update_slot: u64) -> Self {
        Self {
            active: region.is_active(current_slot, user_update_slot),
            start_offset: region.start_offset().as_inner(),
            end_offset: region.end_offset().as_inner(),
            density: region.density().as_inner(),
            top_level_hidden_take_size: region.top_level_hidden_take_size().as_inner(),
            hidden_filled_size: region.hidden_filled_size().as_inner(),
            total_size: region.total_size().as_inner(),
            filled_size: region.filled_size().as_inner(),
        }
    }

    #[cfg(feature = "serde")]
    fn from_owned(
        region: &crate::owned::TickRegion,
        current_slot: u64,
        user_update_slot: u64,
    ) -> Self {
        Self {
            active: region.is_active(current_slot, user_update_slot),
            start_offset: region.start_offset.as_inner(),
            end_offset: region.end_offset.as_inner(),
            density: region.density.as_inner(),
            top_level_hidden_take_size: region.top_level_hidden_take_size.as_inner(),
            hidden_filled_size: region.hidden_filled_size.as_inner(),
            total_size: region.total_size.as_inner(),
            filled_size: region.filled_size.as_inner(),
        }
    }
}

/// One tick of a spline's ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LadderTick {
    price: u64,
    /// Lots shown in the L2 book.
    visible: u64,
    /// Lots usable only when this tick takes FIFO liquidity (step 3); never shown.
    hidden: u64,
}

/// No risk cap on a side.
const UNLIMITED: u64 = u64::MAX;

/// One spline's per-tick ladder on each side, with each side's remaining
/// risk capacity in base lots.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SplineLadder {
    bids: Vec<LadderTick>,
    asks: Vec<LadderTick>,
    /// Lots the spline may still fill on each side: limits what step 3 takes
    /// and, after it, what is shown.
    bid_risk: u64,
    ask_risk: u64,
}

impl SplineLadder {
    /// `(bid_cap, ask_cap)`: the side's risk capacity in base lots.
    fn build(
        mid: u64,
        bid_base_width: u64,
        ask_base_width: u64,
        bid_regions: impl Iterator<Item = RegionParams>,
        ask_regions: impl Iterator<Item = RegionParams>,
        (bid_cap, ask_cap): (u64, u64),
    ) -> Self {
        let mut ladder = Self {
            bids: Vec::new(),
            asks: Vec::new(),
            bid_risk: bid_cap,
            ask_risk: ask_cap,
        };
        // Shown size counts down the cap across the side's regions, in
        // region order (nearest to mid first), as in Phoenix's function.
        let mut shown_left = bid_cap;
        for region in bid_regions {
            push_region_ticks(
                &mut ladder.bids,
                mid,
                bid_base_width,
                true,
                &region,
                &mut shown_left,
            );
        }
        let mut shown_left = ask_cap;
        for region in ask_regions {
            push_region_ticks(
                &mut ladder.asks,
                mid,
                ask_base_width,
                false,
                &region,
                &mut shown_left,
            );
        }
        ladder
    }
}

/// Trims a side's shown size to `risk`, keeping the ticks nearest to mid
/// (ladder order) and cutting the far end.
fn trim_to_risk(ticks: &mut [LadderTick], risk: u64) {
    let mut left = risk;
    for tick in ticks {
        tick.visible = tick.visible.min(left);
        left -= tick.visible;
    }
}

/// Appends one region's ticks, as Phoenix's `liquidity_levels_from_regions`
/// does (`owned/internal.rs`): ticks run over `[start_offset + base_width,
/// end_offset + base_width)` from mid, `density` lots each, and `filled_size`
/// is consumed starting at the first tick (fills happen nearest mid first).
///
/// Two additions to Phoenix's function: the ladder also stops once the
/// region's unfilled size (`total_size - filled_size`) is shown, so it never
/// shows more than the region holds; and the first tick with size carries the
/// region's remaining hidden take size (`top_level_hidden_take_size -
/// hidden_filled_size`), used only when matching FIFO.
///
/// `shown_left` is the side's remaining risk capacity: the ladder stops when
/// it runs out (the last tick may be partial), like Phoenix's `lots_remaining`.
fn push_region_ticks(
    out: &mut Vec<LadderTick>,
    mid: u64,
    base_width: u64,
    is_bid: bool,
    region: &RegionParams,
    shown_left: &mut u64,
) {
    if !region.active || region.density == 0 {
        return;
    }
    let density = region.density;
    let mut unfilled = region.total_size.saturating_sub(region.filled_size);
    let mut hidden = region
        .top_level_hidden_take_size
        .saturating_sub(region.hidden_filled_size);

    // Whole ticks already filled are skipped arithmetically, not one by one.
    let mut offset = region
        .start_offset
        .saturating_add(base_width)
        .saturating_add(region.filled_size / density);
    let mut filled_at_tick = region.filled_size % density;
    let end = region.end_offset.saturating_add(base_width);

    while offset < end && unfilled > 0 && *shown_left > 0 {
        let price = if is_bid {
            // A bid tick at or below price 0 can't exist; deeper ticks neither.
            match mid.checked_sub(offset) {
                Some(price) if price > 0 => price,
                _ => break,
            }
        } else {
            mid.saturating_add(offset)
        };
        let lots = (density - filled_at_tick).min(unfilled).min(*shown_left);
        filled_at_tick = 0;
        *shown_left -= lots;
        out.push(LadderTick {
            price,
            visible: lots,
            hidden: std::mem::take(&mut hidden),
        });
        unfilled -= lots;
        offset += 1;
    }
}

/// Steps 3 to 5 of the module docs: match splines against FIFO (unless
/// `rules` turns it off), slide crossed splines, then merge into the FIFO
/// book.
fn build_levels(
    mut fifo_bids: BTreeMap<u64, u64>,
    mut fifo_asks: BTreeMap<u64, u64>,
    mut ladders: Vec<SplineLadder>,
    rules: L2Rules,
) -> L2LevelMaps {
    if rules.splines_take_fifo {
        match_splines_against_fifo(&mut ladders, &mut fifo_asks, true);
        match_splines_against_fifo(&mut ladders, &mut fifo_bids, false);
    }
    // What the FIFO takes used up is no longer shown (risk caps).
    for ladder in &mut ladders {
        trim_to_risk(&mut ladder.bids, ladder.bid_risk);
        trim_to_risk(&mut ladder.asks, ladder.ask_risk);
    }

    let mut spline_bids: BTreeMap<u64, u64> = BTreeMap::new();
    let mut spline_asks: BTreeMap<u64, u64> = BTreeMap::new();
    for ladder in &ladders {
        for tick in ladder.bids.iter().filter(|t| t.visible > 0) {
            *spline_bids.entry(tick.price).or_insert(0) += tick.visible;
        }
        for tick in ladder.asks.iter().filter(|t| t.visible > 0) {
            *spline_asks.entry(tick.price).or_insert(0) += tick.visible;
        }
    }

    slide_crossed_splines(&mut spline_bids, &mut spline_asks);

    // Merge: a spline level crossing the best FIFO price on the other side is
    // not shown. After step 3 this can only happen at prices step 3 left alone.
    let best_fifo_ask = fifo_asks.keys().next().copied();
    let best_fifo_bid = fifo_bids.keys().next_back().copied();
    let mut bids = fifo_bids;
    let mut asks = fifo_asks;
    for (price, lots) in spline_bids {
        if best_fifo_ask.is_none_or(|ask| price < ask) {
            *bids.entry(price).or_insert(0) += lots;
        }
    }
    for (price, lots) in spline_asks {
        if best_fifo_bid.is_none_or(|bid| price > bid) {
            *asks.entry(price).or_insert(0) += lots;
        }
    }

    L2LevelMaps { bids, asks }
}

/// Step 3: spline ticks on one side take the opposite FIFO side while they
/// cross it. `spline_is_bid` picks the spline side (bids take FIFO asks).
///
/// Spline ticks are processed best price first, ties in spline-index order,
/// then in ladder order. Each tick takes the best FIFO price first, using its
/// visible size, then its hidden size, never more than the side's remaining
/// risk capacity (which every take uses up).
fn match_splines_against_fifo(
    ladders: &mut [SplineLadder],
    fifo: &mut BTreeMap<u64, u64>,
    spline_is_bid: bool,
) {
    let crosses = |spline_price: u64, fifo_price: u64| {
        if spline_is_bid {
            spline_price >= fifo_price
        } else {
            spline_price <= fifo_price
        }
    };
    let best_fifo = |fifo: &BTreeMap<u64, u64>| {
        if spline_is_bid {
            fifo.keys().next().copied()
        } else {
            fifo.keys().next_back().copied()
        }
    };
    let Some(best) = best_fifo(fifo) else {
        return;
    };

    // Only crossing ticks are collected: normally none, so no allocation.
    let mut crossing: Vec<(u64, usize, usize)> = Vec::new();
    for (spline, ladder) in ladders.iter().enumerate() {
        let ticks = if spline_is_bid {
            &ladder.bids
        } else {
            &ladder.asks
        };
        for (index, tick) in ticks.iter().enumerate() {
            if crosses(tick.price, best) {
                crossing.push((tick.price, spline, index));
            }
        }
    }
    if crossing.is_empty() {
        return;
    }
    if spline_is_bid {
        crossing.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    } else {
        crossing.sort_unstable();
    }

    for (price, spline, index) in crossing {
        let ladder = &mut ladders[spline];
        let (tick, risk) = if spline_is_bid {
            (&mut ladder.bids[index], &mut ladder.bid_risk)
        } else {
            (&mut ladder.asks[index], &mut ladder.ask_risk)
        };
        loop {
            let Some(fifo_price) = best_fifo(fifo) else {
                return;
            };
            if !crosses(price, fifo_price) {
                // Later ticks are priced worse, so none of them cross either.
                return;
            }
            let capacity = (tick.visible + tick.hidden).min(*risk);
            if capacity == 0 {
                break;
            }
            let Some(fifo_lots) = fifo.get_mut(&fifo_price) else {
                return;
            };
            let taken = capacity.min(*fifo_lots);
            *fifo_lots -= taken;
            *risk -= taken;
            if *fifo_lots == 0 {
                fifo.remove(&fifo_price);
            }
            let from_visible = taken.min(tick.visible);
            tick.visible -= from_visible;
            tick.hidden -= taken - from_visible;
        }
    }
}

/// Step 4: if the best spline bid >= the best spline ask, slide both sides
/// to the price pair that maximizes matched volume.
///
/// Two pointers start at the best bid and best ask and walk toward each other.
/// Each tracks its cumulative size (bids at or above it, asks at or below it).
/// The pointer with the smaller size moves one tick; on a tie both move. If
/// they meet at tick `t`, the pair is `(t - 1, t)` when the ask size is larger,
/// else `(t, t + 1)`. If a tie makes them pass each other, the pair is where
/// they land (one tick apart). Bids above `slide_bid` move to it and asks below
/// `slide_ask` move to it; sizes are kept.
///
/// Empty ticks are skipped in one step, so the cost depends on the number of
/// levels inside the crossing, not on how many ticks wide it is.
fn slide_crossed_splines(bids: &mut BTreeMap<u64, u64>, asks: &mut BTreeMap<u64, u64>) {
    let (Some((&best_bid, &bid_lots)), Some((&best_ask, &ask_lots))) =
        (bids.iter().next_back(), asks.iter().next())
    else {
        return;
    };
    if best_bid < best_ask {
        return;
    }

    let (mut pb, mut pa) = (best_bid, best_ask);
    let (mut cum_bid, mut cum_ask) = (bid_lots, ask_lots);
    while pb > pa {
        let gap = pb - pa;
        // How far each pointer can move before it reaches its next level
        // (or the other pointer).
        let to_next_bid = bids
            .range(..pb)
            .next_back()
            .map_or(gap, |(&p, _)| (pb - p).min(gap));
        let to_next_ask = asks
            .range(pa + 1..)
            .next()
            .map_or(gap, |(&p, _)| (p - pa).min(gap));
        let (move_bid, move_ask) = match cum_bid.cmp(&cum_ask) {
            std::cmp::Ordering::Less => (to_next_bid, 0),
            std::cmp::Ordering::Greater => (0, to_next_ask),
            std::cmp::Ordering::Equal => {
                // Both move one tick per step: they meet in the middle (even
                // gap) or pass each other by one tick (odd gap).
                let step = to_next_bid.min(to_next_ask).min((gap / 2).max(1));
                (step, step)
            }
        };
        if move_bid > 0 {
            pb -= move_bid;
            cum_bid += bids.get(&pb).copied().unwrap_or(0);
        }
        if move_ask > 0 {
            pa += move_ask;
            cum_ask += asks.get(&pa).copied().unwrap_or(0);
        }
    }

    let (slide_bid, slide_ask) = if pb == pa {
        if cum_ask > cum_bid {
            (pb.saturating_sub(1), pb)
        } else {
            (pb, pb + 1)
        }
    } else {
        (pb, pa)
    };

    let above: Vec<u64> = bids.range(slide_bid + 1..).map(|(&p, _)| p).collect();
    let moved: u64 = above.iter().filter_map(|p| bids.remove(p)).sum();
    if moved > 0 {
        *bids.entry(slide_bid).or_insert(0) += moved;
    }
    let below: Vec<u64> = asks.range(..slide_ask).map(|(&p, _)| p).collect();
    let moved: u64 = below.iter().filter_map(|p| asks.remove(p)).sum();
    if moved > 0 {
        *asks.entry(slide_ask).or_insert(0) += moved;
    }
}

fn levels_to_vec(
    levels: &BTreeMap<u64, u64>,
    calc: &MarketCalculator,
    is_bid: bool,
) -> Vec<L2BookLevel> {
    let to_level = |(price_ticks, quantity_lots): (&u64, &u64)| L2BookLevel {
        price_usd: calc.ticks_to_price(Ticks::new(*price_ticks)),
        price_ticks: *price_ticks,
        quantity_base_lots: *quantity_lots,
        quantity_base_units: calc.base_lots_to_units(BaseLots::new(*quantity_lots)),
    };
    if is_bid {
        levels.iter().rev().map(to_level).collect()
    } else {
        levels.iter().map(to_level).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(start: u64, end: u64, density: u64, total: u64, filled: u64) -> RegionParams {
        RegionParams {
            active: true,
            start_offset: start,
            end_offset: end,
            density,
            top_level_hidden_take_size: 0,
            hidden_filled_size: 0,
            total_size: total,
            filled_size: filled,
        }
    }

    fn tick(price: u64, visible: u64, hidden: u64) -> LadderTick {
        LadderTick {
            price,
            visible,
            hidden,
        }
    }

    fn map(levels: &[(u64, u64)]) -> BTreeMap<u64, u64> {
        levels.iter().copied().collect()
    }

    fn ladder(bids: &[(u64, u64)], asks: &[(u64, u64)]) -> SplineLadder {
        SplineLadder {
            bids: bids.iter().map(|&(p, l)| tick(p, l, 0)).collect(),
            asks: asks.iter().map(|&(p, l)| tick(p, l, 0)).collect(),
            bid_risk: UNLIMITED,
            ask_risk: UNLIMITED,
        }
    }

    /// `push_region_ticks` with no risk cap.
    fn push(out: &mut Vec<LadderTick>, mid: u64, bw: u64, is_bid: bool, r: &RegionParams) {
        push_region_ticks(out, mid, bw, is_bid, r, &mut UNLIMITED.clone());
    }

    // --- ladder -----------------------------------------------------------

    #[test]
    fn ladder_adds_base_width_and_excludes_end_tick() {
        let mut out = Vec::new();
        // Offsets [0, 3) plus base width 1 → ticks 1, 2, 3 from mid.
        push(&mut out, 1000, 1, true, &region(0, 3, 10, 30, 0));
        assert_eq!(
            out,
            vec![tick(999, 10, 0), tick(998, 10, 0), tick(997, 10, 0)]
        );

        let mut out = Vec::new();
        push(&mut out, 1000, 2, false, &region(1, 3, 10, 20, 0));
        assert_eq!(out, vec![tick(1003, 10, 0), tick(1004, 10, 0)]);
    }

    #[test]
    fn ladder_takes_fills_from_the_first_ticks() {
        let mut out = Vec::new();
        // 25 filled of 40: first two ticks gone, third has 5 left, fourth 10.
        push(&mut out, 1000, 0, false, &region(0, 4, 10, 40, 25));
        assert_eq!(out, vec![tick(1002, 5, 0), tick(1003, 10, 0)]);
    }

    #[test]
    fn ladder_never_shows_more_than_unfilled_size() {
        let mut out = Vec::new();
        push(&mut out, 1000, 0, false, &region(0, 10, 10, 25, 0));
        assert_eq!(
            out,
            vec![tick(1000, 10, 0), tick(1001, 10, 0), tick(1002, 5, 0)]
        );
    }

    #[test]
    fn ladder_skips_inactive_and_empty_regions() {
        let mut out = Vec::new();
        let mut inactive = region(0, 3, 10, 30, 0);
        inactive.active = false;
        push(&mut out, 1000, 0, true, &inactive);
        push(&mut out, 1000, 0, true, &region(0, 3, 0, 30, 0));
        assert!(out.is_empty());
    }

    #[test]
    fn ladder_puts_remaining_hidden_size_on_first_shown_tick() {
        let mut r = region(0, 3, 10, 30, 12);
        r.top_level_hidden_take_size = 50;
        r.hidden_filled_size = 20;
        let mut out = Vec::new();
        push(&mut out, 1000, 0, false, &r);
        assert_eq!(out, vec![tick(1001, 8, 30), tick(1002, 10, 0)]);
    }

    // --- FIFO -------------------------------------------------------------

    #[test]
    fn fifo_expiry() {
        let mut levels = BTreeMap::new();
        add_fifo_order(&mut levels, 10, 1, None, 100);
        add_fifo_order(&mut levels, 11, 1, Some(0), 100);
        add_fifo_order(&mut levels, 12, 1, Some(100), 100);
        add_fifo_order(&mut levels, 13, 1, Some(99), 100);
        assert_eq!(levels, map(&[(10, 1), (11, 1), (12, 1)]));
    }

    // --- step 3: splines vs FIFO -------------------------------------------

    #[test]
    fn crossing_spline_bid_takes_fifo_asks_best_first() {
        let mut ladders = vec![ladder(&[(102, 10), (101, 10), (100, 10)], &[])];
        let mut fifo_asks = map(&[(100, 4), (101, 20), (103, 5)]);
        match_splines_against_fifo(&mut ladders, &mut fifo_asks, true);
        // 102 takes 4 @100 and 6 @101; 101 takes 10 @101; 100 no longer crosses.
        assert_eq!(fifo_asks, map(&[(101, 4), (103, 5)]));
        assert_eq!(
            ladders[0].bids,
            vec![tick(102, 0, 0), tick(101, 0, 0), tick(100, 10, 0)]
        );
    }

    #[test]
    fn hidden_size_is_used_after_visible_and_never_shown() {
        let mut ladders = vec![SplineLadder {
            bids: vec![],
            asks: vec![tick(98, 5, 10), tick(99, 5, 0)],
            bid_risk: UNLIMITED,
            ask_risk: UNLIMITED,
        }];
        let mut fifo_bids = map(&[(99, 12), (100, 1)]);
        match_splines_against_fifo(&mut ladders, &mut fifo_bids, false);
        // 98 takes 1 @100 (visible), then 12 @99: its last 4 visible and 8 of
        // its 10 hidden. FIFO is used up, so 99 takes nothing.
        assert!(fifo_bids.is_empty());
        assert_eq!(ladders[0].asks, vec![tick(98, 0, 2), tick(99, 5, 0)]);

        // The 2 hidden lots left at 98 are not shown.
        let out = build_levels(BTreeMap::new(), BTreeMap::new(), ladders, L2Rules::default());
        assert_eq!(out.asks, map(&[(99, 5)]));
    }

    #[test]
    fn equal_spline_prices_take_fifo_in_spline_order() {
        let mut ladders = vec![ladder(&[(100, 5)], &[]), ladder(&[(100, 5)], &[])];
        let mut fifo_asks = map(&[(100, 7)]);
        match_splines_against_fifo(&mut ladders, &mut fifo_asks, true);
        assert!(fifo_asks.is_empty());
        assert_eq!(ladders[0].bids, vec![tick(100, 0, 0)]);
        assert_eq!(ladders[1].bids, vec![tick(100, 3, 0)]);
    }

    // --- step 4: slide ----------------------------------------------------

    #[test]
    fn uncrossed_splines_are_left_alone() {
        let mut bids = map(&[(99, 5)]);
        let mut asks = map(&[(100, 5)]);
        slide_crossed_splines(&mut bids, &mut asks);
        assert_eq!((bids, asks), (map(&[(99, 5)]), map(&[(100, 5)])));
    }

    #[test]
    fn touching_splines_slide_to_larger_ask() {
        // Meet at 100 immediately; ask size larger → (99, 100).
        let mut bids = map(&[(100, 5), (98, 1)]);
        let mut asks = map(&[(100, 8)]);
        slide_crossed_splines(&mut bids, &mut asks);
        assert_eq!(bids, map(&[(99, 5), (98, 1)]));
        assert_eq!(asks, map(&[(100, 8)]));
    }

    #[test]
    fn touching_splines_slide_bid_stays_when_not_smaller() {
        // Meet at 100; ask size not larger → (100, 101).
        let mut bids = map(&[(100, 8)]);
        let mut asks = map(&[(100, 8)]);
        slide_crossed_splines(&mut bids, &mut asks);
        assert_eq!(bids, map(&[(100, 8)]));
        assert_eq!(asks, map(&[(101, 8)]));
    }

    #[test]
    fn smaller_side_moves_until_pointers_meet() {
        let mut bids = map(&[(103, 2), (102, 2), (101, 10)]);
        let mut asks = map(&[(100, 3), (101, 3), (102, 3), (103, 3)]);
        // pb103 c2 / pa100 c3 → bid moves: pb102 c4
        // pb102 c4 / pa100 c3 → ask moves: pa101 c6
        // pb102 c4 / pa101 c6 → bid moves: pb101 c14, meet at 101
        // ask 6 < bid 14 → (101, 102)
        slide_crossed_splines(&mut bids, &mut asks);
        assert_eq!(bids, map(&[(101, 14)]));
        assert_eq!(asks, map(&[(102, 9), (103, 3)]));
    }

    #[test]
    fn tie_that_passes_lands_one_tick_apart() {
        // Gap 1 with equal sizes: both move, pb 100, pa 101.
        let mut bids = map(&[(101, 5)]);
        let mut asks = map(&[(100, 5)]);
        slide_crossed_splines(&mut bids, &mut asks);
        assert_eq!(bids, map(&[(100, 5)]));
        assert_eq!(asks, map(&[(101, 5)]));
    }

    #[test]
    fn wide_empty_crossing_is_walked_in_steps() {
        // Gap of a million ticks with equal sizes: meet in the middle.
        let mut bids = map(&[(2_000_000, 5)]);
        let mut asks = map(&[(1_000_000, 5)]);
        slide_crossed_splines(&mut bids, &mut asks);
        assert_eq!(bids, map(&[(1_500_000, 5)]));
        assert_eq!(asks, map(&[(1_500_001, 5)]));
    }

    // --- step 5 and the whole pipeline --------------------------------------

    #[test]
    fn merge_keeps_fifo_and_drops_crossing_spline_levels() {
        // Spline ask 101 (2 lots, no hidden size) takes 2 of the FIFO bid's 3 at
        // 102 and is used up; the FIFO bid keeps 1.
        let ladders = vec![ladder(&[(98, 5)], &[(101, 2), (103, 4)])];
        let out = build_levels(map(&[(102, 3), (97, 1)]), map(&[(104, 6)]), ladders, L2Rules::default());
        assert_eq!(out.bids, map(&[(102, 1), (98, 5), (97, 1)]));
        // Spline ask 103 is above the best FIFO bid (102), so it stays.
        assert_eq!(out.asks, map(&[(103, 4), (104, 6)]));
    }

    #[test]
    fn without_step_3_fifo_is_kept_and_crossing_splines_dropped() {
        // As above, but splines don't take FIFO: the FIFO bid keeps all 3 at
        // 102 and the spline ask 101 (<= 102) is not shown.
        let ladders = vec![ladder(&[(98, 5)], &[(101, 2), (103, 4)])];
        let rules = L2Rules { splines_take_fifo: false };
        let out = build_levels(map(&[(102, 3), (97, 1)]), map(&[(104, 6)]), ladders, rules);
        assert_eq!(out.bids, map(&[(102, 3), (98, 5), (97, 1)]));
        assert_eq!(out.asks, map(&[(103, 4), (104, 6)]));
    }

    #[test]
    fn without_step_3_crossing_splines_still_slide() {
        // Spline A: bid 101 (10), ask 102 (10). Spline B: bid 103 (4), ask 100 (6).
        // FIFO ask 102 (3) is not taken. The splines slide to (101, 102) as in
        // the full pipeline, but with B's whole 4: bids 101:14; then spline
        // levels at or above the FIFO ask 102 would be dropped (none here).
        let ladders = vec![
            ladder(&[(101, 10)], &[(102, 10)]),
            ladder(&[(103, 4)], &[(100, 6)]),
        ];
        let rules = L2Rules { splines_take_fifo: false };
        let out = build_levels(BTreeMap::new(), map(&[(102, 3)]), ladders, rules);
        assert_eq!(out.bids, map(&[(101, 14)]));
        assert_eq!(out.asks, map(&[(102, 19)]));
    }

    #[test]
    fn pipeline_matches_fifo_then_slides_then_merges() {
        // Spline A: bid 101 (10), ask 102 (10). Spline B: bid 103 (4), ask 100 (6).
        // FIFO ask 102 (3): B's bid 103 takes 3 → B bid 103 has 1 left.
        // Spline book: bids 103:1, 101:10; asks 100:6, 102:10 — crossed.
        // pb 103 (1) < pa 100 (6) → pb 101 (11); 6 < 11 → pa 101 (6, no level);
        // they meet at 101 and the ask size is smaller → (101, 102).
        let ladders = vec![
            ladder(&[(101, 10)], &[(102, 10)]),
            ladder(&[(103, 4)], &[(100, 6)]),
        ];
        let out = build_levels(BTreeMap::new(), map(&[(102, 3)]), ladders, L2Rules::default());
        assert_eq!(out.bids, map(&[(101, 11)]));
        assert_eq!(out.asks, map(&[(102, 16)]));
    }

    // --- risk capacity ------------------------------------------------------

    #[test]
    fn capacity_cuts_the_ladder_far_end_across_regions() {
        // Two regions of 3 ticks x 10 lots; cap 45 → 10,10,10 | 10,5.
        let near = region(0, 3, 10, 30, 0);
        let far = region(3, 6, 10, 30, 0);
        let l = SplineLadder::build(1000, 0, 0, [].into_iter(), [near, far].into_iter(), (0, 45));
        let lots: Vec<_> = l.asks.iter().map(|t| (t.price, t.visible)).collect();
        assert_eq!(
            lots,
            vec![(1000, 10), (1001, 10), (1002, 10), (1003, 10), (1004, 5)]
        );
        // Bid cap 0: no bid ladder.
        let l = SplineLadder::build(1000, 0, 0, [near].into_iter(), [].into_iter(), (0, 0));
        assert!(l.bids.is_empty());
    }

    #[test]
    fn phoenix_worked_example_ladder() {
        // Phoenix support (2026-12-03): bid ticks of 25 lots with 10 filled at
        // the top, bid cap 60 → 15, 25, 20, then nothing.
        let bids = region(0, 4, 25, 100, 10);
        let l = SplineLadder::build(1000, 0, 0, [bids].into_iter(), [].into_iter(), (60, 0));
        let lots: Vec<_> = l.bids.iter().map(|t| (t.price, t.visible)).collect();
        assert_eq!(lots, vec![(1000, 15), (999, 25), (998, 20)]);
    }

    #[test]
    fn fifo_takes_use_up_risk_and_shown_size_is_trimmed() {
        // Ask ladder 98:5 (+10 hidden), 99:5, 100:5; risk 12.
        let mut l = SplineLadder {
            bids: vec![],
            asks: vec![tick(98, 5, 10), tick(99, 5, 0), tick(100, 5, 0)],
            bid_risk: UNLIMITED,
            ask_risk: 12,
        };
        let mut fifo_bids = map(&[(98, 20)]);
        match_splines_against_fifo(std::slice::from_mut(&mut l), &mut fifo_bids, false);
        // 98 can take 5 visible + 10 hidden = 15, but only 12 of risk.
        assert_eq!(fifo_bids, map(&[(98, 8)]));
        assert_eq!(l.ask_risk, 0);
        // Nothing left to show.
        let out = build_levels(BTreeMap::new(), BTreeMap::new(), vec![l], L2Rules::default());
        assert!(out.asks.is_empty());
    }

    #[test]
    fn shown_size_after_takes_keeps_the_near_ticks() {
        // Risk 10 = what is shown; a take of 3 hidden lots leaves 7 to show.
        let l = SplineLadder {
            bids: vec![],
            asks: vec![tick(98, 0, 3), tick(99, 5, 0), tick(100, 5, 0)],
            bid_risk: UNLIMITED,
            ask_risk: 10,
        };
        let out = build_levels(map(&[(98, 3)]), BTreeMap::new(), vec![l], L2Rules::default());
        assert!(out.bids.is_empty());
        assert_eq!(out.asks, map(&[(99, 5), (100, 2)]));
    }
}
