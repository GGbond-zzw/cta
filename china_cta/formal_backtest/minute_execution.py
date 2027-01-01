"""Causal opening-window execution, independent of daily signal construction."""

from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path
import json
from functools import lru_cache
from time import perf_counter

import pandas as pd


@dataclass(frozen=True)
class MinuteExecutionPolicy:
    window_minutes: int = 10
    participation_rate: float = 0.25
    slippage_ticks: float = 1.0
    exclude_unverified_first_minute: bool = True
    sealed_limit_zero_fill: bool = True
    roll_close_lead_minutes: int = 0
    continue_until_complete: bool = False
    quality_error_settlement: bool = False
    quality_exception_sessions: tuple[str, ...] = ()
    price_method: str = 'minute_vwap'

    def __post_init__(self):
        if self.price_method not in ('minute_vwap', 'minute_close'):
            raise ValueError('Unknown minute price method')
        if self.price_method == 'minute_close' and self.quality_error_settlement:
            raise ValueError('Minute-close execution forbids automatic exceptional force settlements')
        if self.window_minutes not in (5, 10, 15):
            raise ValueError("Opening window must be 5, 10 or 15 minutes")
        if not 0 < self.participation_rate <= 1 or self.slippage_ticks < 0:
            raise ValueError("Invalid participation rate or slippage")
        if not 0 <= self.roll_close_lead_minutes < self.window_minutes:
            raise ValueError("Invalid roll closing lead")


def exceptional_window_price(frame, multiplier):
    prices = pd.to_numeric(frame.close, errors='coerce')
    volume = pd.to_numeric(frame.volume, errors='coerce')
    turnover = pd.to_numeric(frame.total_turnover, errors='coerce')
    valid_price = prices.map(isfinite) & prices.gt(0)
    if not valid_price.any():
        raise ValueError('No valid first-window prices for exceptional settlement')
    valid_volume = volume.map(isfinite) & volume.ge(0)
    valid_turnover = turnover.map(isfinite) & turnover.ge(0)
    if valid_volume.all() and valid_turnover.all() and volume.sum()>0:
        active = volume.gt(0)
        vwap = turnover[active]/(volume[active]*multiplier)
        if turnover[active].gt(0).all() and turnover.loc[~active].eq(0).all() and (
            vwap.ge(frame.loc[active,'low']-1e-6) & vwap.le(frame.loc[active,'high']+1e-6)).all():
            return float(turnover.sum()/(volume.sum()*multiplier)), 'first_window_turnover_vwap'
    usable = valid_price & valid_volume & volume.gt(0)
    if usable.any():
        return float((prices[usable]*volume[usable]).sum()/volume[usable].sum()), 'volume_weighted_minute_close_proxy'
    return float(prices[valid_price].mean()), 'available_minute_close_mean_proxy'


@dataclass(frozen=True)
class OutstandingOrder:
    order_book_id: str
    signed_quantity: int
    position_effect: str = "OPEN"


@lru_cache(maxsize=8192)
def product_of(contract):
    return ''.join(letter for letter in contract if letter.isalpha()).upper()


def opening_budget(contract, targets, actual, unit_notionals, pending=(), target_budgets=None):
    product = product_of(contract)
    selected = {key: quantity for key, quantity in targets.items() if quantity and product_of(key) == product}
    signs = {1 if quantity > 0 else -1 for quantity in selected.values()}
    if len(signs) > 1:
        raise ValueError("Mixed target directions within one product are not supported")
    direction = next(iter(signs), 0)
    related = {key for key in actual if actual[key] and product_of(key) == product} | set(selected)
    orders = [order for order in pending if product_of(order.order_book_id) == product and order.signed_quantity]
    related.update(order.order_book_id for order in orders)
    for identifier in related | {contract}:
        if not isfinite(float(unit_notionals[identifier])) or unit_notionals[identifier] <= 0:
            raise ValueError(f"Missing known unit notional: {identifier}")
    budget = (sum(abs(quantity)*unit_notionals[key] for key, quantity in selected.items())
              if target_budgets is None else float(target_budgets.get(product, 0)))
    occupied = sum(abs(actual.get(key, 0))*unit_notionals[key] for key in related)
    reserved = sum(abs(order.signed_quantity)*unit_notionals[order.order_book_id]
                   for order in orders if order.position_effect == "OPEN")
    opposite = any(quantity*direction < 0 for key, quantity in actual.items() if product_of(key) == product)
    opposite = opposite or any(order.signed_quantity*direction < 0 for order in orders if order.position_effect == "OPEN")
    room = max(0, budget-occupied-reserved)
    lots = floor(room/unit_notionals[contract] + 1e-10) if direction and not opposite else 0
    return dict(product=product, product_target_notional=budget, actual_gross_notional=occupied,
                pending_open_notional=reserved, available_notional=room, max_open_lots=lots,
                opposite_position_or_order=opposite)


def plan_slice(actual, target, remaining_minutes):
    if remaining_minutes <= 0:
        raise ValueError("No remaining minutes")
    delta = int(target) - int(actual)
    amount = ceil(abs(delta) / remaining_minutes)
    if actual and actual * delta < 0:
        amount = min(amount, abs(actual))
    return amount if delta > 0 else -amount


def valid_minute_ohlc(bar):
    values = [float(bar[field]) for field in ('open','high','low','close')]
    if any(not isfinite(value) or value <= 0 for value in values):
        return False
    opening, high, low, close = values
    return low <= min(opening,close) <= max(opening,close) <= high


def minute_liquidity(bar, multiplier, tick, side, policy):
    if policy.price_method == 'minute_close':
        required = ('open', 'high', 'low', 'close', 'volume')
        if any(not isfinite(float(bar[field])) for field in required):
            return 0, None, 'invalid_minute_ohlcv'
        volume = float(bar['volume'])
        if volume < 0 or min(float(bar[field]) for field in required[:-1]) <= 0:
            return 0, None, 'invalid_minute_ohlcv'
        if not valid_minute_ohlc(bar):
            return 0, None, 'invalid_minute_ohlcv'
        if not isfinite(tick) or tick <= 0:
            raise ValueError('Invalid tick size')
        if volume == 0:
            return 0, None, 'zero_volume'
        if policy.exclude_unverified_first_minute and bar.get('first_minute',False):
            return 0, None, 'auction_unverified_first_minute_excluded'
        upper, lower = float(bar['limit_up']), float(bar['limit_down'])
        if not isfinite(upper) or not isfinite(lower) or not 0 < lower <= upper:
            raise ValueError('Missing known daily price limits')
        sealed = float(bar['high']) == float(bar['low']) and (float(bar['high']) >= upper or float(bar['low']) <= lower)
        price = float(bar['close'])+side*tick*policy.slippage_ticks
        if (policy.sealed_limit_zero_fill and sealed) or price > upper or price < lower:
            return 0, None, 'price_limit'
        return floor(volume*policy.participation_rate), price, 'minute_close'
    required = ("open", "high", "low", "close", "volume", "total_turnover")
    if any(not isfinite(float(bar[field])) for field in required):
        raise ValueError("Missing/nonfinite minute data; daily fallback forbidden")
    volume, turnover = float(bar["volume"]), float(bar["total_turnover"])
    if volume < 0 or turnover < 0 or multiplier <= 0 or tick <= 0:
        raise ValueError("Invalid volume, turnover, multiplier or tick")
    if volume == 0:
        if turnover != 0:
            raise ValueError("Nonzero turnover with zero volume")
        return 0, None, "zero_volume"
    if turnover == 0:
        raise ValueError("Positive minute volume but missing/zero turnover; VWAP unavailable")
    vwap = turnover / (volume * multiplier)
    if not float(bar["low"]) - tick * 1e-6 <= vwap <= float(bar["high"]) + tick * 1e-6:
        raise ValueError("Minute VWAP outside OHLC: check volume/turnover units")
    if policy.exclude_unverified_first_minute and bar.get("first_minute", False):
        return 0, None, "auction_unverified_first_minute_excluded"
    upper, lower = float(bar["limit_up"]), float(bar["limit_down"])
    if not isfinite(upper) or not isfinite(lower) or not 0 < lower <= upper:
        raise ValueError("Missing known daily price limits")
    sealed = float(bar["high"]) == float(bar["low"]) and (
        float(bar["high"]) >= upper or float(bar["low"]) <= lower
    )
    price = vwap + side * tick * policy.slippage_ticks
    if (policy.sealed_limit_zero_fill and sealed) or price > upper or price < lower:
        return 0, None, "price_limit"
    return floor(volume * policy.participation_rate), price, "minute_vwap"


class RQDataOpeningWindows:
    """Read provider-dated sessions; absent bars never become zero-volume bars."""

    def __init__(self, daily_bars, instruments, tick_sizes, policy, cache_dir):
        from china_cta.data.rqdata_adapter import RQDataAdapter

        self.adapter = RQDataAdapter()
        self.daily = daily_bars.set_index(["trading_date", "order_book_id"])
        self.multipliers = instruments.drop_duplicates("order_book_id").set_index("order_book_id").contract_multiplier
        self.tick_sizes = tick_sizes
        self.policy = policy
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sources = []
        self.cache_hits = self.cache_writes = 0
        self.read_seconds = 0.
        self.prepared = None

    def enable_prepared_cache(self, path):
        """Store only validated full sessions. Scope the database to one run/year."""
        import sqlite3
        self.prepared = sqlite3.connect(path)
        self.prepared.execute("CREATE TABLE IF NOT EXISTS bars (key TEXT PRIMARY KEY, payload BLOB)")
        self.prepared.commit()

    def close_cache(self):
        if self.prepared is not None:
            self.prepared.commit()
            self.prepared.close()
            self.prepared = None

    def reference_notionals(self, contracts, trading_date):
        date = pd.Timestamp(trading_date).normalize()
        result = {}
        for contract in contracts:
            quote = self.daily.loc[(date, contract)]
            value = float(quote.prev_close)*float(self.multipliers.loc[contract])
            if not isfinite(value) or value <= 0:
                raise ValueError(f"Missing previous known close: {contract} {date}")
            result[contract] = value
        return result

    def get_opening(self, contract, trading_date):
        return self.get(contract, trading_date, opening_only=True)

    def get(self, contract, trading_date, opening_only=False):
        import rqdatac

        trading_date = pd.Timestamp(trading_date).normalize()
        key = f"{contract}_{trading_date:%Y%m%d}"
        path = self.cache_dir / (key + ".parquet")
        sessions_path = self.cache_dir / (key + "_sessions.json")
        started = perf_counter()
        cache_key = None
        if self.prepared is not None and not opening_only and path.exists() and sessions_path.exists():
            import hashlib
            import pyarrow as pa
            quote = self.daily.loc[(trading_date, contract)]
            meta = (key, str(self.policy), float(self.multipliers.loc[contract]),
                    float(self.tick_sizes[contract]), float(quote.limit_up), float(quote.limit_down))
            cache_key = hashlib.sha256(repr(meta).encode()+hashlib.sha256(path.read_bytes()).digest()
                                       +sessions_path.read_bytes()).hexdigest()
            hit = self.prepared.execute("SELECT payload FROM bars WHERE key=?", (cache_key,)).fetchone()
            if hit:
                frame = pa.ipc.open_stream(hit[0]).read_all().to_pandas()
                self.sources.extend([path, sessions_path])
                self.cache_hits += 1
                self.read_seconds += perf_counter()-started
                return frame
        if sessions_path.exists():
            periods = json.loads(sessions_path.read_text(encoding="utf-8"))
        else:
            self.adapter.connect(lazy=False)
            periods = rqdatac.get_trading_hours(
                contract, date=trading_date, expected_fmt="datetime", frequency="1m"
            )
            if not periods:
                raise ValueError(f"Missing official sessions: {key}")
            periods = [[str(start), str(end)] for start, end in periods]
            sessions_path.write_text(json.dumps(periods), encoding="utf-8")
        start, end = map(pd.Timestamp, periods[0])
        opening = pd.date_range(start, end, freq="min")[:self.policy.window_minutes]
        if len(opening) != self.policy.window_minutes:
            raise ValueError(f"Opening session shorter than window: {key}")
        if opening_only:
            opening_path = self.cache_dir/(key+f'_opening{self.policy.window_minutes}.parquet')
            if opening_path.exists():
                path = opening_path
                frame = pd.read_parquet(path)
            elif path.exists():
                frame = pd.read_parquet(path, filters=[('datetime', '>=', opening[0]), ('datetime', '<=', opening[-1])])
                frame.to_parquet(opening_path, index=False)
                path = opening_path
            else:
                frame = self.adapter.get_bars(
                    contract, opening[0].to_pydatetime(), opening[-1].to_pydatetime(), frequency="1m",
                    fields=["open", "high", "low", "close", "volume", "total_turnover"],
                )
                frame = frame.loc[frame.datetime.between(opening[0], opening[-1])].copy()
                frame.to_parquet(opening_path, index=False)
                path = opening_path
        elif path.exists():
            frame = pd.read_parquet(path)
        else:
            frame = self.adapter.get_bars(
                contract, trading_date, trading_date, frequency="1m",
                fields=["open", "high", "low", "close", "volume", "total_turnover"],
            )
            frame.to_parquet(path, index=False)
        if frame.datetime.duplicated().any() or not frame.trading_date.eq(trading_date).all():
            raise ValueError(f"Invalid minute timestamps/trading date: {key}")
        expected = pd.DatetimeIndex(sorted({stamp for begin,finish in periods for stamp in pd.date_range(begin,finish,freq='min')})) if self.policy.continue_until_complete and not opening_only else opening
        frame = frame.set_index("datetime").reindex(expected)
        if frame.loc[opening].order_book_id.isna().any() and not self.policy.quality_error_settlement and self.policy.price_method != 'minute_close':
            raise ValueError(f"Missing opening minutes: {key}")
        quote = self.daily.loc[(trading_date, contract)]
        frame["limit_up"] = quote.limit_up
        frame["limit_down"] = quote.limit_down
        frame["first_minute"] = frame.index == expected[0]
        frame["minute_number"] = range(len(frame))
        exception_key = f'{contract}|{trading_date:%Y-%m-%d}'
        if self.policy.quality_error_settlement or exception_key in self.policy.quality_exception_sessions:
            faults = ['explicitly_registered_quality_fault_session'] if exception_key in self.policy.quality_exception_sessions else []
            for stamp,bar in (frame.loc[opening].iterrows() if self.policy.quality_error_settlement else []):
                try:
                    minute_liquidity(bar,float(self.multipliers.loc[contract]),float(self.tick_sizes[contract]),1,self.policy)
                except ValueError as error:
                    faults.append(f'{stamp}: {error}')
            if faults:
                price,method = exceptional_window_price(frame.loc[opening],float(self.multipliers.loc[contract]))
                frame = frame.loc[frame.index>=opening[-1]].copy()
                if self.policy.price_method == 'minute_vwap':
                    for field in ['open','high','low','close']:
                        frame[field] = price
                    frame['volume'] = 0.
                    frame['total_turnover'] = 0.
                frame['special_execution_price'] = price
                frame['special_settlement'] = True
                frame['special_reason'] = '; '.join(faults)
                frame['special_price_method'] = method
                frame['special_price_asof'] = str(opening[-1])
                frame['first_minute'] = False
        if cache_key is not None:
            table = pa.Table.from_pandas(frame, preserve_index=True)
            sink = pa.BufferOutputStream()
            with pa.ipc.new_stream(sink, table.schema, options=pa.ipc.IpcWriteOptions(compression="lz4")) as writer:
                writer.write_table(table)
            self.prepared.execute("INSERT OR REPLACE INTO bars VALUES (?,?)",(cache_key, sink.getvalue().to_pybytes()))
            self.cache_writes += 1
            if not self.cache_writes % 256:
                self.prepared.commit()
        self.read_seconds += perf_counter()-started
        self.sources.extend([path, sessions_path])
        return frame


class _MinuteBar(dict):
    @property
    def minute_number(self):
        return self["minute_number"]

    @property
    def close(self):
        return self["close"]

    def copy(self):
        return _MinuteBar(self)


def _stream_minutes(windows, after=None, through=None):
    # Keep chronological and contract ordering without materializing a day of Series.
    from heapq import merge
    from itertools import groupby
    def stream(contract, frame):
        start = 0 if after is None else frame.index.searchsorted(after, side="right")
        stop = len(frame) if through is None else frame.index.searchsorted(through, side="right")
        fields = tuple(frame.columns)
        for row in frame.iloc[start:stop].itertuples(index=True, name=None):
            yield row[0], contract, _MinuteBar(zip(fields, row[1:]))
    for stamp, group in groupby(merge(*(stream(c, f) for c,f in windows.items())), key=lambda item:item[0]):
        yield stamp, {c:b for _,c,b in group}


def opening_close_mean(frame, periods, count=15):
    if not periods or count < 1:
        raise ValueError('Missing official session or invalid minute count')
    start, end = map(pd.Timestamp, periods[0])
    expected = pd.date_range(start, end, freq='min')[:count]
    if len(expected) != count or frame.datetime.duplicated().any():
        raise ValueError('Incomplete or duplicate opening timestamps')
    values = frame.set_index('datetime').close.reindex(expected)
    if not values.map(isfinite).all() or values.le(0).any():
        raise ValueError('All opening minute closes must be finite and positive')
    return float(values.mean()), expected[-1]


class OpeningMeanExecutor:
    def __init__(self, prices, tick_sizes=None, slippage_ticks=0):
        self.prices = prices
        self.tick_sizes = tick_sizes or {}
        self.slippage_ticks = float(slippage_ticks)
        if not isfinite(self.slippage_ticks) or self.slippage_ticks < 0:
            raise ValueError('Invalid mean-price slippage')
        self.audit = []
        self.risk_audit = []
        self.actual_risk_positions = []

    def execute(self, trading_date, targets, positions, submit, pending_orders=None, target_budgets=None):
        if pending_orders is not None and list(pending_orders()):
            raise ValueError('Idealized direct execution cannot carry pending orders')
        contracts = sorted(set(targets) | set(positions()))
        quotes = {contract: self.prices(contract, trading_date) for contract in contracts
                  if targets.get(contract, 0) != positions().get(contract, 0)}
        for timestamp in sorted({stamp for price, stamp in quotes.values()}):
            for closing in [True, False]:
                for contract, (price, stamp) in quotes.items():
                    if stamp != timestamp:
                        continue
                    current = int(positions().get(contract, 0))
                    target = int(targets.get(contract, 0))
                    reducing = current != 0 and (target == 0 or current*target < 0 or abs(target) < abs(current))
                    if closing != reducing:
                        continue
                    interim = 0 if current*target < 0 else target
                    quantity = interim-current
                    if not quantity:
                        continue
                    tick = float(self.tick_sizes.get(contract, 0))
                    if self.slippage_ticks and (not isfinite(tick) or tick <= 0):
                        raise ValueError('Missing positive contract tick size: '+contract)
                    fill_price = price+(1 if quantity > 0 else -1)*tick*self.slippage_ticks
                    if not isfinite(fill_price) or fill_price <= 0:
                        raise ValueError('Invalid slipped mean price')
                    filled = int(submit(contract, quantity, quantity, fill_price, stamp))
                    if filled != quantity:
                        raise RuntimeError('Direct-fill target rejected by native account; no synthetic fill permitted')
                    self.audit.append(dict(trading_date=trading_date, order_book_id=contract,
                                           price=fill_price, reference_price=price, slippage_ticks=self.slippage_ticks,
                                           datetime=stamp, filled=filled,
                                           reason='idealized_first15_close_mean_no_volume_gate'))


class OpeningWindowExecutor:
    def __init__(self, provider, policy):
        self.provider = provider
        self.policy = policy
        self.compact_calibration = False
        self.audit = []
        self.risk_audit = []
        self.actual_risk_positions = []
        self.completion_audit = []

    def execute(self, trading_date, targets, positions, submit, pending_orders=None, target_budgets=None, process_reports=None):
        pending_orders = pending_orders or (lambda: [])
        initial_pending = list(pending_orders())
        contracts = sorted({key for key, value in targets.items() if value} | {key for key, value in positions().items() if value})
        contracts = sorted(set(contracts) | {order.order_book_id for order in initial_pending})
        unit_notionals = self.provider.reference_notionals(contracts, trading_date)
        if target_budgets is None:
            target_budgets = {}
            for contract, quantity in targets.items():
                if quantity:
                    product = product_of(contract)
                    target_budgets[product] = target_budgets.get(product, 0)+abs(quantity)*unit_notionals[contract]
        rolling_products = {product_of(key) for key,value in positions().items() if value and targets.get(key,0) == 0}
        rolling_products.update(product_of(order.order_book_id) for order in initial_pending)
        price_times = {contract: "previous_session_close" for contract in contracts}
        opening_reader = getattr(self.provider, 'get_opening', self.provider.get)
        # Prefer a single read of an existing full session. Never reuse a
        # partial opening frame as the remainder of a session.
        full = set()
        windows = {}
        for contract in contracts:
            if (type(self.provider) is RQDataOpeningWindows and self.policy.continue_until_complete
                    and (self.provider.cache_dir / f"{contract}_{pd.Timestamp(trading_date):%Y%m%d}.parquet").exists()):
                windows[contract] = self.provider.get(contract, trading_date)
                full.add(contract)
            else:
                windows[contract] = opening_reader(contract, trading_date)
        def minute_events():
            partial = [c for c in contracts if c not in full]
            if not partial or not hasattr(self.provider, 'get_opening'):
                yield from _stream_minutes(windows)
                return
            boundary = min((windows[c].index.max() for c in partial if not windows[c].empty), default=None)
            last_seen = None
            for stamp, bars in _stream_minutes(windows, through=boundary):
                last_seen = stamp
                yield stamp, bars
            if not self.policy.continue_until_complete:
                return
            actual = positions()
            if all(actual.get(c,0)==targets.get(c,0) for c in contracts) and not list(pending_orders()):
                return
            for c in partial:
                windows[c] = self.provider.get(c, trading_date)
            yield from _stream_minutes(windows, after=last_seen)
        for stamp, bars in minute_events():
            if process_reports is not None:
                process_reports(stamp-pd.Timedelta(minutes=1))
            actual = positions()
            pending = list(pending_orders())
            if self.policy.continue_until_complete and all(actual.get(contract,0)==targets.get(contract,0) for contract in contracts) and not pending:
                break
            current_budgets = dict(target_budgets)
            for product in set(current_budgets)-rolling_products:
                current_budgets[product] = sum(abs(quantity)*unit_notionals[key]
                    for key,quantity in targets.items() if quantity and product_of(key) == product)
            plans = []
            for contract, bar in sorted(bars.items()):
                current = int(actual.get(contract, 0))
                target = int(targets.get(contract, 0))
                remaining = max(1, self.policy.window_minutes - int(bar.minute_number))
                if current and ((target == 0 and product_of(contract) in rolling_products and current_budgets.get(product_of(contract),0) > 0) or current*target < 0):
                    remaining = max(1, remaining-self.policy.roll_close_lead_minutes)
                quantity = plan_slice(current, target, remaining)
                plans.append((not (current and current * quantity < 0), contract, current, target, quantity))
            guarded_plans = []
            reservations = list(pending)
            for opening, contract, current, target, quantity in sorted(plans):
                allowance = opening_budget(contract, targets, actual, unit_notionals, reservations, current_budgets)
                proposed = quantity
                if opening:
                    quantity = (1 if quantity > 0 else -1)*min(abs(quantity), allowance['max_open_lots']) if quantity else 0
                    if quantity:
                        reservations.append(OutstandingOrder(contract, quantity))
                else:
                    awaiting_close = sum(abs(order.signed_quantity) for order in pending
                        if order.order_book_id == contract and order.position_effect != "OPEN")
                    quantity = (1 if quantity > 0 else -1)*min(abs(quantity), max(0, abs(current)-awaiting_close))
                potential = allowance['actual_gross_notional']+allowance['pending_open_notional']+(abs(quantity)*unit_notionals[contract] if opening else 0)
                if opening and quantity and potential > allowance['product_target_notional']+1e-6:
                    raise RuntimeError("Submitted opening order exceeds product notional budget")
                guarded_plans.append((contract, current, target, quantity, proposed, allowance, potential, unit_notionals[contract]))
            used = {}
            for contract, current, target, quantity, proposed, allowance, potential, reference_unit in guarded_plans:
                bar = bars[contract]
                side = 1 if quantity > 0 else -1
                allowlisted = f'{contract}|{pd.Timestamp(trading_date):%Y-%m-%d}' in self.policy.quality_exception_sessions
                special = bool(bar.get('special_settlement',False)) and (self.policy.price_method != 'minute_close' or allowlisted)
                if special:
                    capacity, price, reason = abs(quantity),float(bar.get('special_execution_price',bar.close)),'special_data_quality_settlement'
                else:
                    try:
                        capacity, price, reason = minute_liquidity(
                            bar, float(self.provider.multipliers.loc[contract]),
                            float(self.provider.tick_sizes[contract]), side, self.policy,
                        )
                    except ValueError as error:
                        if not self.policy.quality_error_settlement or int(bar.minute_number)<self.policy.window_minutes-1:
                            raise
                        price,method = exceptional_window_price(windows[contract].iloc[:self.policy.window_minutes],float(self.provider.multipliers.loc[contract]))
                        special = True
                        capacity,reason = abs(quantity),'special_data_quality_settlement'
                        bar = bar.copy()
                        bar['close'] = price
                        bar['special_reason'] = str(error)
                        bar['special_price_method'] = method
                        bar['special_price_asof'] = str(windows[contract].index[self.policy.window_minutes-1])
                        bars[contract] = bar
                allowed = min(abs(quantity), max(0, capacity - used.get(contract, 0)))
                signed_allowed = side * allowed
                filled = int(submit(contract, quantity, signed_allowed, price, stamp)) if quantity else 0
                if abs(filled) > allowed or filled * quantity < 0:
                    raise RuntimeError("Broker fill exceeded submitted quantity/minute capacity")
                used[contract] = used.get(contract, 0) + abs(filled)
                after = int(positions().get(contract, 0))
                if after != current + filled:
                    raise RuntimeError("Actual position does not reconcile with fills")
                if not self.compact_calibration or (special and filled):
                    outstanding_after = sum(abs(order.signed_quantity) for order in pending_orders()
                        if order.order_book_id == contract)
                    self.audit.append(dict(
                        trading_date=pd.Timestamp(trading_date), datetime=stamp,
                        submitted_at=stamp-pd.Timedelta(minutes=1), order_book_id=contract,
                        target=target, before=current, submitted=quantity, capacity=capacity,
                        filled=filled, cancelled=abs(quantity)-abs(filled) if not outstanding_after else None, after=after,
                        unfilled=abs(quantity)-abs(filled),outstanding_unconfirmed_quantity=outstanding_after,
                        remaining=target-after, execution_price=price, reason=reason,
                        proposed_before_roll_guard=proposed, reference_unit_notional=reference_unit,
                        product_target_notional=allowance['product_target_notional'],
                        actual_gross_before=allowance['actual_gross_notional'],
                        pending_open_notional=allowance['pending_open_notional'],
                        max_open_lots=allowance['max_open_lots'],
                        potential_notional_after_submission=potential,
                        roll_guard_binding=quantity != proposed,
                        extended_execution=int(bar.minute_number)>=self.policy.window_minutes,
                        special_settlement=special,
                        special_reason=bar.get('special_reason',''),
                        special_price_method=bar.get('special_price_method',''),
                        special_price_asof=bar.get('special_price_asof',''),
                        liquidity_cap_overridden=special,
                    ))
            for contract, bar in bars.items():
                if self.policy.price_method == 'minute_close' and not valid_minute_ohlc(bar):
                    continue
                close = float(bar['close'])
                if not isfinite(close) or close <= 0:
                    if self.policy.price_method == 'minute_close':
                        continue
                    raise ValueError("Invalid completed minute close for actual-risk marking")
                unit_notionals[contract] = close*float(self.provider.multipliers.loc[contract])
                price_times[contract] = str(stamp)
            self.record_actual_risk(trading_date, stamp, targets, positions(), unit_notionals,
                                    list(pending_orders()), current_budgets, price_times)
        for contract in contracts:
            actual = int(positions().get(contract,0))
            self.completion_audit.append(dict(trading_date=pd.Timestamp(trading_date),order_book_id=contract,
                target=int(targets.get(contract,0)),actual=actual,remaining=int(targets.get(contract,0))-actual,
                complete=actual==targets.get(contract,0),policy='continue_to_last_available_session' if self.policy.continue_until_complete else 'opening_window_only'))

    def record_actual_risk(self, trading_date, stamp, targets, actual, units, pending, budgets, price_times):
        if self.compact_calibration:
            return
        held_by_product, selected_by_product = {}, {}
        for source, grouped in ((actual, held_by_product), (targets, selected_by_product)):
            for key, value in source.items():
                if value:
                    grouped.setdefault(product_of(key), {})[key] = value
        products = set(held_by_product) | set(budgets) | {product_of(key) for key in units}
        for contract, quantity in actual.items():
            if quantity:
                self.actual_risk_positions.append(dict(trading_date=pd.Timestamp(trading_date),datetime=stamp,
                    order_book_id=contract,product=product_of(contract),quantity=quantity,
                    unit_notional=units[contract],signed_notional=quantity*units[contract],
                    price_known_at=price_times[contract],target_quantity=targets.get(contract,0),
                    valuation_is_current_minute=price_times[contract] == str(stamp),
                    residual_old_contract=targets.get(contract,0) == 0,in_actual_risk_book=True))
        for product in sorted(products):
            held = held_by_product.get(product, {})
            selected = selected_by_product.get(product, {})
            signed = sum(value*units[key] for key,value in held.items())
            gross = sum(abs(value)*units[key] for key,value in held.items())
            target_signed = sum(value*units[key] for key,value in selected.items())
            pending_gross = sum(abs(order.signed_quantity)*units[order.order_book_id] for order in pending
                if product_of(order.order_book_id) == product and order.position_effect == 'OPEN')
            budget = budgets.get(product, 0)
            direction = 1 if target_signed > 0 else -1 if target_signed < 0 else 0
            self.risk_audit.append(dict(trading_date=pd.Timestamp(trading_date),datetime=stamp,product=product,
                budget_notional=budget,marked_target_notional=target_signed,actual_signed_notional=signed,
                actual_gross_notional=gross,pending_open_notional=pending_gross,
                signed_gap_to_marked_target=signed-target_signed,gross_excess_over_budget=max(0,gross+pending_gross-budget),
                residual_old_contracts=sum(key not in selected for key in held),
                actual_product_outside_target=bool(held and not selected),
                opposite_direction=any(value*direction < 0 for value in held.values()),
                actual_contract_quantities_match_target=all(actual.get(key,0) == targets.get(key,0)
                    for key in set(held)|set(selected)),actual_risk_book_complete=True))


def install_native_minute_bridge(environment):
    from rqalpha.const import INSTRUMENT_TYPE
    from rqalpha.mod.rqalpha_mod_sys_simulation.matcher.bar_matcher import DefaultBarMatcher
    from rqalpha.mod.rqalpha_mod_sys_simulation.matcher.base import OrderCancelled

    class CausalMinuteMatcher(DefaultBarMatcher):
        active_fill = None

        def _get_deal_price(self, order, instrument, open_auction=False):
            if self.active_fill is None:
                return super()._get_deal_price(order, instrument, open_auction)
            return self.active_fill[2]

        def _get_execution_price(self, order, deal_price, open_auction=False):
            if self.active_fill is None:
                return super()._get_execution_price(order, deal_price, open_auction)
            return deal_price

        def _get_liquidity_limited_fill(self, order, instrument, open_auction=False):
            if self.active_fill is None:
                return super()._get_liquidity_limited_fill(order, instrument, open_auction)
            contract, allowed, _ = self.active_fill
            capacity = allowed - self._turnover[contract]
            if order.order_book_id != contract or capacity <= 0:
                raise OrderCancelled("No remaining minute capacity")
            return min(order.unfilled_quantity, capacity)

    broker = environment.broker
    matcher = CausalMinuteMatcher(environment, broker._mod_config, True)
    broker.register_matcher(INSTRUMENT_TYPE.FUTURE, matcher)
    broker._get_matcher.cache_clear()
    return matcher


def execute_native_window(executor, context, targets, matcher, order_to, target_budgets=None):
    from rqalpha.environment import Environment

    environment = Environment.get_instance()

    def positions():
        result = {}
        for position in context.portfolio.get_positions():
            sign = -1 if "SHORT" in str(position.direction).upper() else 1
            if position.quantity and result.get(position.order_book_id,0)*sign < 0:
                raise ValueError("Gross long/short hedges in one contract require a non-netted risk adapter")
            result[position.order_book_id] = result.get(position.order_book_id, 0) + sign * int(position.quantity)
        return result

    def submit(contract, planned, allowed, price, stamp):
        if not allowed:
            return 0
        before = positions().get(contract, 0)
        previous_time = environment.calendar_dt, environment.trading_dt
        previous_limit = matcher._price_limit
        matcher.active_fill = contract, abs(allowed), price
        matcher._turnover.clear()
        matcher._price_limit = False
        try:
            environment.update_time(stamp.to_pydatetime(), pd.Timestamp(previous_time[1]).normalize().replace(
                hour=stamp.hour, minute=stamp.minute).to_pydatetime())
            order_to(contract, before + planned)
            for order in list(environment.broker.get_open_orders()):
                if not order.is_final():
                    environment.broker.cancel_order(order)
        finally:
            environment.update_time(*previous_time)
            matcher._price_limit = previous_limit
            matcher.active_fill = None
        return positions().get(contract, 0) - before

    def pending_orders():
        result = []
        for order in environment.broker.get_open_orders():
            if not order.is_final():
                sign = 1 if str(order.side).upper().endswith('BUY') else -1
                effect = 'OPEN' if str(order.position_effect).upper().endswith('OPEN') else 'CLOSE'
                result.append(OutstandingOrder(order.order_book_id,sign*int(order.unfilled_quantity),effect))
        return result

    executor.execute(pd.Timestamp(environment.trading_dt).normalize(), targets, positions, submit,
                     pending_orders=pending_orders,target_budgets=target_budgets)
