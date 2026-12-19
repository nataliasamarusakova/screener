"""Coinalyze perpetual-market screener and Telegram observer."""

# v1.1.7: applies playwright-stealth 2.x to the browser context before page creation.
# v1.1.6: fixes higher-low event identity, research fetch retries/symbols, Spot gap age and cooldown persistence.
# v1.1.5: adds immutable, descriptive signal-open telemetry; entry rules unchanged.
# v1.1.4: retest freshness is enforced independently from the breakout/retest
# lookback window. The production quality OI floor is $30m.
__version__ = "1.1.7"
