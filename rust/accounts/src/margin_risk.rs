//! Margin-based spline risk capacity, for L2 books built from account data.
//!
//! Phoenix caps how much a spline can fill by its maker's margin as well as by
//! the spline's optional `max_position_size`. The rule, as Phoenix described
//! it (support, 2026-12-03):
//!
//! 1. `C` = the maker's portfolio-wide **effective collateral**: quote
//!    collateral + discounted uPnL + unsettled funding + discounted spot
//!    collateral, over every market. It is not free collateral: margin used
//!    elsewhere is not subtracted.
//! 2. `C' = C - trunc(C * leverage_decrease_in_bps / 10_000)`.
//! 3. `max_abs` = the position size whose initial margin equals `C'` under the
//!    market's leverage tiers, at `p = mark_ticks * tick_size` (in tier 0:
//!    `min(C' * leverage / p, tier0_bound)`).
//! 4. `bid = max(max_abs - position, 0)`, `ask = max(max_abs + position, 0)`,
//!    then the minimum with the position-limit capacity when the spline has
//!    limits.
//! 5. The capacity is used from the best tick outward (the L2 builder's
//!    `SplineRiskCapacity`).
//!
//! Everything here reads raw account bytes with unaligned copies (Geyser
//! account data is not 8-aligned) and allocates nothing once [`RiskInputs`]
//! has grown to the number of assets, so it can run on every account write.
//!
//! The arithmetic follows `phoenix-rise-math`: uPnL and its discount
//! (`margin.rs` `compute_market_margin`), unsettled funding (same), spot
//! collateral valuation and its discount curve (`spot_collateral.rs`), and the
//! position margin `ceil(price * size / leverage(size))`
//! (`margin_calc.rs` `existing_position_margin`, `leverage_tiers.rs`).

use phoenix_rise_math::{BaseLots, LeverageTiers};

use crate::common::PhoenixAccountDecodeError;
use crate::global_config::GlobalConfig;
use crate::perp_asset_map::PerpAssetMap;
use crate::spot_collateral::SpotCollateralMetadata;

const BPS: i128 = 10_000;

/// The margin inputs of one perp asset, from its PerpAssetMap entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssetRisk {
    pub asset_id: u32,
    /// The validated mark price (`oracle_price.mark_price.price.ticks`).
    /// `finalized_mark_price` is not used: it reads 0 on mainnet.
    pub mark_price_ticks: u64,
    /// Quote lots per base lot per tick.
    pub tick_size: u64,
    pub base_lot_decimals: i8,
    /// Share of positive uPnL counted as collateral, in basis points.
    pub upnl_risk_factor_bps: u64,
    /// Quote lots per base lot.
    pub cumulative_funding_rate: i64,
    pub leverage_tiers: LeverageTiers,
}

impl AssetRisk {
    /// Mark price in quote lots per base lot.
    #[inline]
    pub fn price_per_base_lot(&self) -> u128 {
        u128::from(self.mark_price_ticks) * u128::from(self.tick_size)
    }
}

/// How one spot collateral asset is valued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpotRisk {
    /// Position-map key (`NATIVE_SOL_ASSET_INDEX` or the `0xFFFE_xxxx` band).
    pub asset_index: u32,
    /// Quote lots per base lot of the pricing market.
    pub price_per_base_lot: u64,
    /// The asset's native units in one base lot of the pricing market.
    pub native_units_per_base_lot: u64,
    pub max_global_balance: u64,
    pub min_margin_discount_bps: u64,
    pub max_margin_discount_bps: u64,
}

/// Every asset's margin inputs, refreshed from the PerpAssetMap (and the
/// GlobalConfig for native SOL collateral) on each write.
#[derive(Clone, Debug, Default)]
pub struct RiskInputs {
    /// Active perp assets sorted by asset id. Ids are sparse (mainnet has
    /// ~110 assets with ids up to 131,100), so not a table indexed by id.
    assets: Vec<AssetRisk>,
    spots: Vec<SpotRisk>,
}

impl RiskInputs {
    #[cfg(test)]
    pub(crate) fn from_parts(mut assets: Vec<AssetRisk>, spots: Vec<SpotRisk>) -> Self {
        assets.sort_unstable_by_key(|a| a.asset_id);
        Self { assets, spots }
    }

    /// The perp asset's inputs, if it is listed and active.
    #[inline]
    pub fn asset(&self, asset_id: u64) -> Option<&AssetRisk> {
        let id = u32::try_from(asset_id).ok()?;
        self.assets
            .binary_search_by_key(&id, |a| a.asset_id)
            .ok()
            .map(|i| &self.assets[i])
    }

    /// The spot collateral asset's valuation, if it is configured, active and
    /// priced.
    #[inline]
    pub fn spot(&self, asset_index: u32) -> Option<&SpotRisk> {
        self.spots.iter().find(|s| s.asset_index == asset_index)
    }

    /// Re-reads every asset from the PerpAssetMap account and, when given, the
    /// native SOL collateral configuration from the GlobalConfig account.
    /// Reuses its buffers.
    pub fn update(
        &mut self,
        perp_asset_map: &[u8],
        global_config: Option<&[u8]>,
    ) -> Result<(), PhoenixAccountDecodeError> {
        let map = PerpAssetMap::try_from_account_bytes(perp_asset_map)?;
        self.assets.clear();
        map.for_each_asset_risk(|risk| self.assets.push(risk))?;
        // Map order is insertion order, normally already by id: then this is
        // one pass and no sort.
        if !self.assets.is_sorted_by_key(|a| a.asset_id) {
            self.assets.sort_unstable_by_key(|a| a.asset_id);
        }

        self.spots.clear();
        if let Some(global) = global_config {
            let g = GlobalConfig::try_from_account_bytes(global)?;
            if let Some(s) = self.spot_risk(
                phoenix_rise_math::NATIVE_SOL_ASSET_INDEX,
                g.native_sol_spot_metadata(),
            ) {
                self.spots.push(s);
            }
        }
        for asset in map.spot_collaterals() {
            let asset = asset?;
            if let Some(s) = self.spot_risk(asset.asset_index, &asset.metadata) {
                self.spots.push(s);
            }
        }
        Ok(())
    }

    /// The valuation of one spot asset, or `None` when it is inactive or has
    /// no price (worth zero, like `phoenix-rise-math`'s unpriced collateral).
    ///
    /// A spot asset bound to a perp asset is valued at that perp's **mark**
    /// price: the SDK uses the perp's index price, which the PerpAssetMap
    /// does not carry (`last_known_index_price` reads 0 on mainnet). The two
    /// differ by the mark/index premium, a fraction of a percent.
    fn spot_risk(&self, asset_index: u32, m: &SpotCollateralMetadata) -> Option<SpotRisk> {
        if !m.is_active() || m.max_global_balance() == 0 {
            return None;
        }
        let (price, base_lot_decimals) = match m.get_asset_id() {
            Some(perp) => {
                let a = self.asset(u64::from(perp))?;
                (
                    u64::try_from(a.price_per_base_lot()).ok()?,
                    a.base_lot_decimals,
                )
            }
            None => {
                let p = m.oracle_price()?.price()?;
                (
                    p.ticks.as_inner().checked_mul(p.tick_size.as_inner())?,
                    p.base_lot_decimals,
                )
            }
        };
        if price == 0 {
            return None;
        }
        let gap = i64::from(m.decimals()) - i64::from(base_lot_decimals);
        let native_units_per_base_lot = 10u64.checked_pow(u32::try_from(gap).ok()?)?;
        Some(SpotRisk {
            asset_index,
            price_per_base_lot: price,
            native_units_per_base_lot,
            max_global_balance: m.max_global_balance(),
            min_margin_discount_bps: u64::from(m.min_margin_discount().as_inner()),
            max_margin_discount_bps: u64::from(m.max_margin_discount().as_inner()),
        })
    }
}

/// One perp position's contribution to effective collateral: discounted uPnL
/// plus unsettled funding, in quote lots.
pub(crate) fn position_collateral(
    risk: &AssetRisk,
    base_lots: i64,
    virtual_quote_lots: i64,
    cumulative_funding_snapshot: i64,
) -> i128 {
    // uPnL = virtual quote position + position value at mark.
    let value = i128::from(base_lots) * risk.price_per_base_lot() as i128;
    let upnl = i128::from(virtual_quote_lots) + value;
    // Positive uPnL counts at the uPnL risk factor, rounded up; losses count in
    // full.
    let upnl = if upnl > 0 {
        let n = upnl * i128::from(risk.upnl_risk_factor_bps);
        (n + BPS - 1) / BPS
    } else {
        upnl
    };
    // Unsettled funding: -(cumulative rate - snapshot) * base lots.
    let funding = -(i128::from(risk.cumulative_funding_rate)
        - i128::from(cumulative_funding_snapshot))
        * i128::from(base_lots);
    upnl + funding
}

/// A spot balance's contribution to effective collateral: its notional,
/// floored, times the retained share of the discount curve, floored.
pub(crate) fn spot_collateral(spot: &SpotRisk, balance: u64) -> i128 {
    if balance == 0 || spot.native_units_per_base_lot == 0 {
        return 0;
    }
    let notional = u128::from(balance) * u128::from(spot.price_per_base_lot)
        / u128::from(spot.native_units_per_base_lot);
    let Some(retained) = retained_bps(balance, spot) else {
        return 0;
    };
    (notional * retained / BPS as u128).min(i128::MAX as u128) as i128
}

/// The retained share of a spot balance in basis points: a line from
/// `10_000 - min_discount` at zero balance to `10_000 - max_discount` at
/// `max_global_balance`, clamped there (`spot_collateral.rs`
/// `interpolate_retained_bps`). `None` for an unusable curve (worth zero).
fn retained_bps(balance: u64, spot: &SpotRisk) -> Option<u128> {
    let (min_d, max_d, max_b) = (
        spot.min_margin_discount_bps,
        spot.max_margin_discount_bps,
        spot.max_global_balance,
    );
    if max_b == 0 || min_d > max_d || max_d > BPS as u64 {
        return None;
    }
    let upper = u128::from(BPS as u64 - min_d);
    let lower = u128::from(BPS as u64 - max_d);
    let target = u128::from(balance.min(max_b));
    Some(if target == 0 {
        upper
    } else if target == u128::from(max_b) {
        lower
    } else {
        upper - (upper - lower) * target / u128::from(max_b)
    })
}

/// Initial margin of a position of `size` base lots at the mark price:
/// `ceil(price * size / leverage(size))`, `None` when the leverage is zero.
fn position_margin(risk: &AssetRisk, size: u64) -> Option<u128> {
    if size == 0 {
        return Some(0);
    }
    let leverage = u128::from(
        risk.leverage_tiers
            .get_leverage_constant(BaseLots::new(size))
            .as_inner(),
    );
    if leverage == 0 {
        return None;
    }
    Some((risk.price_per_base_lot() * u128::from(size)).div_ceil(leverage))
}

/// The largest position (base lots, either direction) whose initial margin is
/// at most `collateral`. Margin never falls as size grows (leverage never
/// rises), so a binary search finds it.
pub fn max_position_for_collateral(risk: &AssetRisk, collateral: i128) -> u64 {
    if collateral <= 0 {
        return 0;
    }
    let price = risk.price_per_base_lot();
    if price == 0 {
        return u64::MAX;
    }
    let collateral = collateral as u128;
    let fits = |size: u64| position_margin(risk, size).is_some_and(|m| m <= collateral);
    // Leverage is at most tier 0's, so no larger size can fit.
    let top_leverage = u128::from(
        risk.leverage_tiers
            .get_leverage_constant(BaseLots::new(1))
            .as_inner(),
    )
    .max(1);
    let mut hi = u64::try_from(collateral.saturating_mul(top_leverage) / price).unwrap_or(u64::MAX);
    if fits(hi) {
        return hi;
    }
    let mut lo = 0u64;
    // Invariant: fits(lo), !fits(hi).
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// A spline's margin capacity in base lots, `(bid, ask)`, from its maker's
/// effective collateral and position in this market (steps 2-4 above,
/// without the position limit).
pub fn margin_capacity(
    risk: &AssetRisk,
    effective_collateral: i128,
    leverage_decrease_bps: u64,
    position: i64,
) -> (u64, u64) {
    let haircut = effective_collateral * i128::from(leverage_decrease_bps.min(BPS as u64)) / BPS;
    let max_abs = i128::from(max_position_for_collateral(
        risk,
        effective_collateral - haircut,
    ));
    let position = i128::from(position);
    let clamp = |v: i128| u64::try_from(v.max(0)).unwrap_or(u64::MAX);
    (clamp(max_abs - position), clamp(max_abs + position))
}

#[cfg(test)]
mod tests {
    use phoenix_rise_math::{BasisPoints, Constant, LeverageTier};

    use super::*;

    fn tiers(levels: [(u64, u64); 4]) -> LeverageTiers {
        LeverageTiers::new_unchecked(levels.map(|(bound, lev)| LeverageTier {
            upper_bound_size: BaseLots::new(bound),
            max_leverage: Constant::new(lev),
            limit_order_risk_factor: BasisPoints::new(10_000),
        }))
    }

    fn risk(price: u64, tiers: LeverageTiers) -> AssetRisk {
        AssetRisk {
            asset_id: 0,
            mark_price_ticks: price,
            tick_size: 1,
            base_lot_decimals: 0,
            upnl_risk_factor_bps: 5_000,
            cumulative_funding_rate: 0,
            leverage_tiers: tiers,
        }
    }

    /// Phoenix support's worked example (2026-12-03): C = 10,000 with a 20%
    /// haircut, p = 1,000 at 20x: max_abs 160; long 40 gives bid 120, ask 200.
    #[test]
    fn phoenix_worked_example() {
        let r = risk(
            1_000,
            tiers([(1_000, 20), (2_000, 10), (3_000, 5), (4_000, 1)]),
        );
        assert_eq!(max_position_for_collateral(&r, 8_000), 160);
        assert_eq!(margin_capacity(&r, 10_000, 2_000, 40), (120, 200));
        // Short 40 mirrors it; at max_abs long, bids stop and asks double.
        assert_eq!(margin_capacity(&r, 10_000, 2_000, -40), (200, 120));
        assert_eq!(margin_capacity(&r, 10_000, 2_000, 200), (0, 360));
    }

    #[test]
    fn haircut_truncates_and_no_collateral_means_no_capacity() {
        let r = risk(
            1_000,
            tiers([
                (1_000_000, 20),
                (2_000_000, 10),
                (3_000_000, 5),
                (4_000_000, 1),
            ]),
        );
        // 999 * 3,333 / 10,000 = 332.97, truncated to 332 → C' = 667;
        // 667 * 20 / 1,000 = 13.34 → 13 lots.
        assert_eq!(margin_capacity(&r, 999, 3_333, 0), (13, 13));
        assert_eq!(margin_capacity(&r, 0, 0, 0), (0, 0));
        assert_eq!(margin_capacity(&r, -50, 0, 0), (0, 0));
        // A full haircut leaves only reducing the position.
        assert_eq!(margin_capacity(&r, 10_000, 10_000, 7), (0, 7));
        assert_eq!(margin_capacity(&r, 10_000, 10_000, -7), (7, 0));
    }

    #[test]
    fn tier_zero_bound_and_interpolated_tiers() {
        // Like mainnet SOL: 25x up to the bound, then 1x one lot later.
        let r = risk(10, tiers([(100, 25), (101, 1), (102, 1), (103, 1)]));
        assert_eq!(max_position_for_collateral(&r, 40), 100);
        // Enough for 100 lots at 25x (40) but not 101 at 1x (1,010).
        assert_eq!(max_position_for_collateral(&r, 1_009), 100);
        assert_eq!(max_position_for_collateral(&r, 1_010), 101);
        // Linear interpolation between tiers: 20x at 100, 10x at 200; at 150
        // the leverage is 15, margin 150 * 10 / 15 = 100.
        let r = risk(10, tiers([(100, 20), (200, 10), (300, 5), (400, 1)]));
        assert_eq!(max_position_for_collateral(&r, 100), 150);
        // Every size's margin agrees with the search.
        for c in 0..2_000 {
            let x = max_position_for_collateral(&r, c);
            assert!(position_margin(&r, x).unwrap() <= c as u128);
            assert!(position_margin(&r, x + 1).is_none_or(|m| m > c as u128));
        }
    }

    #[test]
    fn upnl_discount_and_funding() {
        let r = AssetRisk {
            cumulative_funding_rate: 7,
            ..risk(100, tiers([(1, 1), (2, 1), (3, 1), (4, 1)]))
        };
        // Long 10 bought for 900 (virtual quote -900), worth 1,000: uPnL +100,
        // half counts (50). Funding: -(7 - 2) * 10 = -50.
        assert_eq!(position_collateral(&r, 10, -900, 2), 0);
        // A loss counts in full: short 10 sold for 900, worth 1,000: -100.
        assert_eq!(position_collateral(&r, -10, 900, 7), -100);
        // Odd gains round up: +3 at 50% → 2.
        assert_eq!(position_collateral(&r, 1, -97, 7), 2);
    }

    #[test]
    fn spot_discount_curve() {
        let s = SpotRisk {
            asset_index: 0,
            price_per_base_lot: 7_300,
            native_units_per_base_lot: 10,
            max_global_balance: 1_000,
            min_margin_discount_bps: 2_000,
            max_margin_discount_bps: 6_000,
        };
        // 100 units = 10 lots = 73,000; at 10% of the cap the retained share is
        // 8,000 - 400 = 7,600 bps.
        assert_eq!(spot_collateral(&s, 100), 73_000 * 7_600 / 10_000);
        assert_eq!(spot_collateral(&s, 5_000), 730_000 * 4_000 / 10_000 * 5);
        assert_eq!(spot_collateral(&s, 0), 0);
    }
}
