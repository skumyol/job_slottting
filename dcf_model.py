"""
DCF Valuation Model for UBS Finance Challenge 2026
Energy Transition Pair: Dongfang Electric (Long) vs Yantai Jereh (Short)
"""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class DCFInputs:
    """Input parameters for DCF valuation"""
    fcf0: float  # Base FCF in billion RMB
    growth_rate: float  # High growth period annual rate
    terminal_growth: float  # Terminal growth rate
    wacc: float  # Discount rate
    years: int = 5  # High growth period years
    shares_outstanding: float = None  # In billions
    net_debt: float = 0  # In billions (negative for net cash)


@dataclass
class DCFResults:
    """Results from DCF valuation"""
    enterprise_value: float
    equity_value: float
    implied_share_price: float
    pv_fcf: float
    pv_terminal: float
    terminal_value: float
    fcf_projections: List[float]
    upside_vs_current: float = None


def calculate_dcf(inputs: DCFInputs) -> DCFResults:
    """
    Calculate DCF valuation with detailed projections.

    Formula:
    - FCF_t = FCF_0 * (1 + g)^t
    - Terminal Value = FCF_n * (1 + g_terminal) / (WACC - g_terminal)
    - PV = Σ(FCF_t / (1 + WACC)^t) + TV / (1 + WACC)^n
    """
    # Project FCFs during high-growth period
    fcf_projections = [
        inputs.fcf0 * (1 + inputs.growth_rate) ** i
        for i in range(1, inputs.years + 1)
    ]

    # Calculate Terminal Value (Gordon Growth Model)
    terminal_fcf = fcf_projections[-1] * (1 + inputs.terminal_growth)
    terminal_value = terminal_fcf / (inputs.wacc - inputs.terminal_growth)

    # Present values
    pv_fcf = sum([
        fcf / (1 + inputs.wacc) ** i
        for i, fcf in enumerate(fcf_projections, 1)
    ])
    pv_terminal = terminal_value / (1 + inputs.wacc) ** inputs.years

    enterprise_value = pv_fcf + pv_terminal
    equity_value = enterprise_value - inputs.net_debt

    # Implied share price
    implied_share_price = None
    if inputs.shares_outstanding:
        implied_share_price = equity_value / inputs.shares_outstanding

    return DCFResults(
        enterprise_value=round(enterprise_value, 2),
        equity_value=round(equity_value, 2),
        implied_share_price=round(implied_share_price, 2) if implied_share_price else None,
        pv_fcf=round(pv_fcf, 2),
        pv_terminal=round(pv_terminal, 2),
        terminal_value=round(terminal_value, 2),
        fcf_projections=[round(f, 2) for f in fcf_projections]
    )


def sensitivity_analysis(
    base_inputs: DCFInputs,
    growth_rates: List[float],
    wacc_rates: List[float],
    current_price: float = None
) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Run sensitivity analysis on growth rate vs WACC.
    Returns: (EV_matrix, Price_matrix)
    """
    ev_matrix = []
    price_matrix = []

    for g in growth_rates:
        ev_row = []
        price_row = []
        for w in wacc_rates:
            inputs = DCFInputs(
                fcf0=base_inputs.fcf0,
                growth_rate=g,
                terminal_growth=base_inputs.terminal_growth,
                wacc=w,
                years=base_inputs.years,
                shares_outstanding=base_inputs.shares_outstanding,
                net_debt=base_inputs.net_debt
            )
            result = calculate_dcf(inputs)
            ev_row.append(result.enterprise_value)
            price_row.append(result.implied_share_price)
        ev_matrix.append(ev_row)
        price_matrix.append(price_row)

    return ev_matrix, price_matrix


def print_dcf_results(name: str, inputs: DCFInputs, results: DCFResults, current_price: float = None):
    """Print formatted DCF results"""
    print(f"\n{'='*60}")
    print(f"  DCF VALUATION: {name}")
    print(f"{'='*60}")

    print(f"\n📊 INPUTS:")
    print(f"   Base FCF (2025):     RMB {inputs.fcf0:.2f} billion")
    print(f"   High Growth Rate:    {inputs.growth_rate*100:.1f}% (for {inputs.years} years)")
    print(f"   Terminal Growth:     {inputs.terminal_growth*100:.1f}%")
    print(f"   WACC:                {inputs.wacc*100:.1f}%")
    if inputs.shares_outstanding:
        print(f"   Shares Outstanding:  {inputs.shares_outstanding:.2f} billion")

    print(f"\n📈 FCF PROJECTIONS (RMB billion):")
    for i, fcf in enumerate(results.fcf_projections, 2026):
        print(f"   {i}: RMB {fcf:>7.2f}")

    print(f"\n💰 VALUATION:")
    print(f"   PV of FCF (5 years): RMB {results.pv_fcf:>8.2f} billion")
    print(f"   Terminal Value:      RMB {results.terminal_value:>8.2f} billion")
    print(f"   PV of Terminal:      RMB {results.pv_terminal:>8.2f} billion")
    print(f"   ─────────────────────────────────────")
    print(f"   ENTERPRISE VALUE:    RMB {results.enterprise_value:>8.2f} billion")
    print(f"   EQUITY VALUE:        RMB {results.equity_value:>8.2f} billion")

    if results.implied_share_price:
        print(f"   IMPLIED PRICE:       RMB {results.implied_share_price:>8.2f}")
        if current_price:
            upside = (results.implied_share_price / current_price - 1) * 100
            print(f"   CURRENT PRICE:       RMB {current_price:>8.2f}")
            print(f"   UPSIDE/DOWNSIDE:     {upside:+.1f}%")


def print_sensitivity_table(
    name: str,
    growth_rates: List[float],
    wacc_rates: List[float],
    matrix: List[List[float]],
    metric: str = "EV (RMB billion)"
):
    """Print formatted sensitivity table"""
    print(f"\n📋 SENSITIVITY ANALYSIS: {name}")
    print(f"   {metric}")
    print(f"\n   Growth \\ WACC  ", end="")
    for w in wacc_rates:
        print(f"{w*100:>6.1f}% ", end="")
    print()
    print("   " + "─" * (10 + len(wacc_rates) * 8))

    for i, g in enumerate(growth_rates):
        print(f"   {g*100:>6.1f}%    │", end="")
        for val in matrix[i]:
            print(f"{val:>8.1f}", end="")
        print()


def main():
    """Main DCF calculations for UBS Finance Challenge"""

    # === DONGFANG ELECTRIC (LONG) ===
    # Based on: 2025 Revenue RMB 78.61B, Net Profit RMB 3.83B
    # Order backlog RMB 140.31B, New orders RMB 117.25B
    # State Grid RMB 4T investment 2026-2030 (15th FYP)

    dongfang_inputs = DCFInputs(
        fcf0=2.5,           # Normalized FCF after working capital adjustment
        growth_rate=0.18,   # 18% - strong order backlog + grid capex tailwind
        terminal_growth=0.04,  # 4% - policy-supported growth, slightly above GDP
        wacc=0.085,         # 8.5% - SOE-linked, policy support lowers risk
        years=5,
        shares_outstanding=3.33,  # ~3.33 billion shares
        net_debt=-5.0       # Net cash position (conservative estimate)
    )

    # Current price estimate (adjust based on actual market data)
    dongfang_current_price = 15.50  # RMB per share (placeholder)

    dongfang_results = calculate_dcf(dongfang_inputs)
    print_dcf_results(
        "Dongfang Electric (LONG)",
        dongfang_inputs,
        dongfang_results,
        dongfang_current_price
    )

    # Sensitivity analysis for Dongfang
    growth_scenarios = [0.15, 0.18, 0.22]  # Base, Base, Bull
    wacc_scenarios = [0.08, 0.085, 0.09, 0.10]

    ev_matrix, price_matrix = sensitivity_analysis(
        dongfang_inputs, growth_scenarios, wacc_scenarios, dongfang_current_price
    )

    print_sensitivity_table(
        "Dongfang - Enterprise Value",
        growth_scenarios, wacc_scenarios, ev_matrix, "EV (RMB billion)"
    )
    print_sensitivity_table(
        "Dongfang - Share Price",
        growth_scenarios, wacc_scenarios, price_matrix, "Price (RMB)"
    )

    # === YANTAI JEREH (SHORT) ===
    # Based on: 2025 Revenue RMB 16.22B, Net Profit RMB 2.68B
    # More stable but lower growth, fossil services exposure

    jereh_inputs = DCFInputs(
        fcf0=2.2,           # More stable FCF profile
        growth_rate=0.08,   # 8% - slower growth, cyclical headwinds
        terminal_growth=0.03,  # 3% - mature, fossil fuel exposure
        wacc=0.095,         # 9.5% - higher risk due to cyclicality
        years=5,
        shares_outstanding=1.03,  # ~1.03 billion shares (verify)
        net_debt=2.0        # Some leverage
    )

    jereh_current_price = 32.00  # RMB per share (placeholder)

    jereh_results = calculate_dcf(jereh_inputs)
    print_dcf_results(
        "Yantai Jereh (SHORT)",
        jereh_inputs,
        jereh_results,
        jereh_current_price
    )

    # Sensitivity for Jereh
    jereh_growth_scenarios = [0.05, 0.08, 0.10]
    jereh_wacc_scenarios = [0.09, 0.095, 0.10, 0.11]

    jereh_ev_matrix, jereh_price_matrix = sensitivity_analysis(
        jereh_inputs, jereh_growth_scenarios, jereh_wacc_scenarios, jereh_current_price
    )

    print_sensitivity_table(
        "Jereh - Enterprise Value",
        jereh_growth_scenarios, jereh_wacc_scenarios, jereh_ev_matrix, "EV (RMB billion)"
    )
    print_sensitivity_table(
        "Jereh - Share Price",
        jereh_growth_scenarios, jereh_wacc_scenarios, jereh_price_matrix, "Price (RMB)"
    )

    # === PAIR TRADE SUMMARY ===
    print(f"\n{'='*60}")
    print(f"  PAIR TRADE THESIS SUMMARY")
    print(f"{'='*60}")

    dongfang_upside = (dongfang_results.implied_share_price / dongfang_current_price - 1) * 100
    jereh_downside = (jereh_results.implied_share_price / jereh_current_price - 1) * 100

    print(f"\n🔼 DONGFANG ELECTRIC (Long):")
    print(f"   Implied EV:      RMB {dongfang_results.enterprise_value:.1f}B")
    print(f"   Implied Price:   RMB {dongfang_results.implied_share_price:.2f}")
    print(f"   Current Price:   RMB {dongfang_current_price:.2f}")
    print(f"   Upside:          {dongfang_upside:+.1f}%")

    print(f"\n🔽 YANTAI JEREH (Short):")
    print(f"   Implied EV:      RMB {jereh_results.enterprise_value:.1f}B")
    print(f"   Implied Price:   RMB {jereh_results.implied_share_price:.2f}")
    print(f"   Current Price:   RMB {jereh_current_price:.2f}")
    print(f"   Downside:        {jereh_downside:+.1f}%")

    spread = dongfang_upside - jereh_downside
    print(f"\n📊 PAIR SPREAD: {spread:.1f} percentage points")

    print(f"\n{'='*60}")
    print(f"  KEY CATALYSTS FOR DONGFANG")
    print(f"{'='*60}")
    print(f"   • State Grid RMB 4T investment (2026-2030)")
    print(f"   • RMB 140.3B order backlog conversion")
    print(f"   • Synchronous condenser technology breakthrough")
    print(f"   • 15th Five-Year Plan policy tailwinds")
    print(f"   • 31% net profit growth in 2025 (vs 21% revenue)")

    print(f"\n{'='*60}")
    print(f"  RISK FACTORS")
    print(f"{'='*60}")
    print(f"   • FCF volatility from working capital swings")
    print(f"   • Large order execution risk")
    print(f"   • Policy dependency (SOE status)")
    print(f"   • Jereh: Oil price cyclicality, fossil transition risk")


if __name__ == "__main__":
    main()
