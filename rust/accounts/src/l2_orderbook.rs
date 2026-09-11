//! L2 orderbook aggregation from on-chain FIFO limit orders and spline liquidity.
//!
//! Phoenix stores resting limit orders in the orderbook account and market-maker
//! spline liquidity in a separate spline collection account. This module merges
//! both sources into a flat price-level book suitable for display or indexing.

use std::collections::BTreeMap;

use phoenix_rise_math::{BaseLots, MarketCalculator, QuoteLotsPerBaseLotPerTick, Ticks};

use crate::orderbook::Orderbook;
use crate::orderbook::OrderbookEntryRef;
use crate::spline_collection::{Spline, SplineCollection, TickRegion};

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

/// Aggregates FIFO resting orders and enabled spline regions into level maps.
pub fn build_l2_orderbook(
    orderbook: &Orderbook<'_>,
    splines: Option<&SplineCollection<'_>>,
    current_slot: u64,
) -> L2LevelMaps {
    let mut bid_levels: BTreeMap<u64, u64> = BTreeMap::new();
    let mut ask_levels: BTreeMap<u64, u64> = BTreeMap::new();

    add_fifo_orders(&mut bid_levels, orderbook.bids_tree.iter());
    add_fifo_orders(&mut ask_levels, orderbook.asks_tree.iter());

    if let Some(collection) = splines {
        for spline_result in collection.iter() {
            let Ok(spline) = spline_result else {
                continue;
            };
            if !spline.is_enabled() {
                continue;
            }
            add_spline_side(&mut bid_levels, &spline, true, current_slot);
            add_spline_side(&mut ask_levels, &spline, false, current_slot);
        }
    }

    // Match Phoenix WS tradeable book: drop levels that cross the spread
    // (typically stale spline liquidity on the wrong side of FIFO top-of-book).
    uncross_l2_levels(&mut bid_levels, &mut ask_levels);

    L2LevelMaps {
        bids: bid_levels,
        asks: ask_levels,
    }
}

/// Remove crossed levels so best bid < best ask, matching Phoenix's filtered WS book.
fn uncross_l2_levels(bid_levels: &mut BTreeMap<u64, u64>, ask_levels: &mut BTreeMap<u64, u64>) {
    if let Some(&best_bid) = bid_levels.keys().next_back() {
        ask_levels.retain(|&tick, _| tick > best_bid);
    }
    if let Some(&best_ask) = ask_levels.keys().next() {
        bid_levels.retain(|&tick, _| tick < best_ask);
    }
}

/// Aggregates FIFO resting orders and enabled spline regions from owned account views.
#[cfg(feature = "serde")]
pub fn build_orderbook_levels(
    orderbook: &crate::owned::Orderbook,
    splines: Option<&crate::owned::SplineCollection>,
    current_slot: u64,
) -> L2LevelMaps {
    let mut bid_levels: BTreeMap<u64, u64> = BTreeMap::new();
    let mut ask_levels: BTreeMap<u64, u64> = BTreeMap::new();

    add_owned_fifo_orders(&mut bid_levels, &orderbook.bids);
    add_owned_fifo_orders(&mut ask_levels, &orderbook.asks);

    if let Some(collection) = splines {
        for spline in collection.enabled_splines() {
            add_owned_spline_side(&mut bid_levels, spline, true, current_slot);
            add_owned_spline_side(&mut ask_levels, spline, false, current_slot);
        }
    }

    // Match Phoenix WS tradeable book: drop levels that cross the spread
    // (typically stale spline liquidity on the wrong side of FIFO top-of-book).
    uncross_l2_levels(&mut bid_levels, &mut ask_levels);

    L2LevelMaps {
        bids: bid_levels,
        asks: ask_levels,
    }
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

fn add_fifo_orders<'a, I>(levels: &mut BTreeMap<u64, u64>, orders: I)
where
    I: Iterator<Item = OrderbookEntryRef<'a>>,
{
    for order in orders {
        let price_ticks = order.price_in_ticks().as_inner();
        let quantity_lots = order.num_base_lots_remaining().as_inner();
        *levels.entry(price_ticks).or_insert(0) += quantity_lots;
    }
}

fn add_spline_side(
    levels: &mut BTreeMap<u64, u64>,
    spline: &Spline,
    is_bid: bool,
    current_slot: u64,
) {
    let mid_ticks = spline.mid_price().as_inner();
    let last_updated_slot = spline.user_update_slot();

    let regions = if is_bid {
        spline.active_bid_regions()
    } else {
        spline.active_ask_regions()
    };

    for region in regions {
        add_spline_region(
            levels,
            mid_ticks,
            region,
            is_bid,
            current_slot,
            last_updated_slot,
        );
    }
}

#[cfg(feature = "serde")]
fn add_owned_fifo_orders(
    levels: &mut BTreeMap<u64, u64>,
    orders: &[crate::owned::OrderbookEntry],
) {
    for order in orders {
        let price_ticks = order.order_id.price_in_ticks.as_inner();
        let quantity_lots = order.order.num_base_lots_remaining;
        *levels.entry(price_ticks).or_insert(0) += quantity_lots;
    }
}

#[cfg(feature = "serde")]
fn add_owned_spline_side(
    levels: &mut BTreeMap<u64, u64>,
    spline: &crate::owned::Spline,
    is_bid: bool,
    current_slot: u64,
) {
    let mid_ticks = spline.mid_price.as_inner();
    let last_updated_slot = spline.user_update_slot;

    let regions = if is_bid {
        spline.active_bid_regions()
    } else {
        spline.active_ask_regions()
    };

    for region in regions {
        add_owned_spline_region(
            levels,
            mid_ticks,
            region,
            is_bid,
            current_slot,
            last_updated_slot,
        );
    }
}

#[cfg(feature = "serde")]
fn add_owned_spline_region(
    levels: &mut BTreeMap<u64, u64>,
    mid_ticks: u64,
    region: &crate::owned::TickRegion,
    is_bid: bool,
    current_slot: u64,
    last_updated_slot: u64,
) {
    if region.is_empty() || !region.is_active(current_slot, last_updated_slot) {
        return;
    }

    let density = region.density.as_inner();
    if density == 0 {
        return;
    }

    let mut remaining = region.unfilled_size().as_inner();
    if remaining == 0 {
        return;
    }

    let start_offset = region.start_offset.as_inner();
    let end_offset = region.end_offset.as_inner();

    add_spline_region_ticks(
        levels,
        mid_ticks,
        start_offset,
        end_offset,
        density,
        &mut remaining,
        is_bid,
    );
}

fn add_spline_region(
    levels: &mut BTreeMap<u64, u64>,
    mid_ticks: u64,
    region: &TickRegion,
    is_bid: bool,
    current_slot: u64,
    last_updated_slot: u64,
) {
    if region.is_empty() || !region.is_active(current_slot, last_updated_slot) {
        return;
    }

    let density = region.density().as_inner();
    if density == 0 {
        return;
    }

    let mut remaining = region.unfilled_size().as_inner();
    if remaining == 0 {
        return;
    }

    let start_offset = region.start_offset().as_inner();
    let end_offset = region.end_offset().as_inner();

    add_spline_region_ticks(
        levels,
        mid_ticks,
        start_offset,
        end_offset,
        density,
        &mut remaining,
        is_bid,
    );
}

fn add_spline_region_ticks(
    levels: &mut BTreeMap<u64, u64>,
    mid_ticks: u64,
    start_offset: u64,
    end_offset: u64,
    density: u64,
    remaining: &mut u64,
    is_bid: bool,
) {
    let (near_tick, far_tick) = if is_bid {
        (
            mid_ticks.saturating_sub(start_offset),
            mid_ticks.saturating_sub(end_offset),
        )
    } else {
        (
            mid_ticks.saturating_add(start_offset),
            mid_ticks.saturating_add(end_offset),
        )
    };

    let (low_tick, high_tick) = if near_tick <= far_tick {
        (near_tick, far_tick)
    } else {
        (far_tick, near_tick)
    };

    if is_bid {
        let mut tick = high_tick;
        loop {
            if *remaining == 0 {
                break;
            }
            let lots = density.min(*remaining);
            *levels.entry(tick).or_insert(0) += lots;
            *remaining -= lots;
            if tick == low_tick {
                break;
            }
            tick = tick.saturating_sub(1);
        }
    } else {
        for tick in low_tick..=high_tick {
            if *remaining == 0 {
                break;
            }
            let lots = density.min(*remaining);
            *levels.entry(tick).or_insert(0) += lots;
            *remaining -= lots;
        }
    }
}

fn levels_to_vec(
    levels: &BTreeMap<u64, u64>,
    calc: &MarketCalculator,
    is_bid: bool,
) -> Vec<L2BookLevel> {
    let iter: Box<dyn Iterator<Item = (&u64, &u64)>> = if is_bid {
        Box::new(levels.iter().rev())
    } else {
        Box::new(levels.iter())
    };

    iter.map(|(price_ticks, quantity_lots)| {
        let ticks = Ticks::new(*price_ticks);
        L2BookLevel {
            price_usd: calc.ticks_to_price(ticks),
            price_ticks: *price_ticks,
            quantity_base_lots: *quantity_lots,
            quantity_base_units: calc.base_lots_to_units(BaseLots::new(*quantity_lots)),
        }
    })
    .collect()
}
