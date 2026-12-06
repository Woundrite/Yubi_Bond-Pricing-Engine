use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use yubi_engine::{
    calibrate_from_bids, generate_synthetic_order_book, run_qa_suite, BondTermSheet, BondValuation,
    BookBuildingRequest, BookBuildingResult, BookBuildingService, CalibratedDemandReport,
    CalibrationParams, CalibrationTarget, DemandAnalysisRequest, DemandAnalysisResult,
    DemandAnalysisService, InvestorBid, MarketSnapshot, MarketSnapshotSpec, PricingEngine,
    PricingRequest, SyntheticBookSpec,
};

#[derive(Parser, Debug)]
#[command(
    name = "yubi-engine",
    version,
    about = "Deterministic Bond Pricing & Primary-Market Book-Building Optimization Engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Runs the full end-to-end evaluation pipeline: pricing, book-building, calibration, QA invariants, and benchmarks.
    RunAll {
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,
        #[arg(long, default_value = "output")]
        output_dir: PathBuf,
        #[arg(long, default_value_t = 1000)]
        bench_batch_size: usize,
    },
    /// Prices a single bond or portfolio of bonds from JSON input.
    Price {
        #[arg(long)]
        market: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Executes primary-market book-building optimization and demand elasticity analysis.
    Bookbuild {
        #[arg(long)]
        market: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
    },
    /// Analyzes standalone demand elasticity, yield-shock scenarios, and finite differences.
    Demand {
        #[arg(long)]
        market: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
    },
    /// Calibrates a demand elasticity model from supplied bids or synthetic order-book parameters.
    Calibrate {
        #[arg(long)]
        market: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Executes the automated invariant verification suite.
    Qa {
        #[arg(long, default_value = "data")]
        data_dir: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Executes warmed latency and parallel-throughput benchmarks.
    Bench {
        #[arg(long, default_value_t = 1000)]
        batch_size: usize,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum PortfolioInput {
    Many(Vec<PricingRequest>),
    Single(Box<PricingRequest>),
}

#[derive(Debug, Deserialize)]
struct CalibrationInput {
    bond: BondTermSheet,
    #[serde(default)]
    settlement_date: Option<chrono::NaiveDate>,
    #[serde(default)]
    target: CalibrationTarget,
    #[serde(default = "default_true")]
    use_concession_over_fair_value: bool,
    #[serde(default)]
    bids: Option<Vec<InvestorBid>>,
    #[serde(default)]
    synthetic: Option<SyntheticBookSpec>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct RunAllSummary {
    priced_bonds: usize,
    clearing_clean_price_pct: rust_decimal::Decimal,
    clearing_ytm: f64,
    clearing_coverage_ratio: f64,
    clearing_price_elasticity: f64,
    demand_base_expected_notional: rust_decimal::Decimal,
    demand_base_price_elasticity: f64,
    qa_passed: usize,
    qa_total: usize,
    batch_parallel_bonds_per_sec: f64,
    parallel_speedup: f64,
    price_only_million_single_thread_bonds_per_sec: f64,
    price_only_million_parallel_bonds_per_sec: f64,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match execute(cli) {
        Ok(ok) => {
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::from(2)
        }
    }
}

fn execute(cli: Cli) -> Result<bool, String> {
    match cli.command {
        Commands::RunAll {
            data_dir,
            output_dir,
            bench_batch_size,
        } => cmd_run_all(&data_dir, &output_dir, bench_batch_size),
        Commands::Price {
            market,
            input,
            output,
        } => cmd_price(&market, &input, output.as_deref()),
        Commands::Bookbuild {
            market,
            input,
            output,
            csv,
        } => cmd_bookbuild(&market, &input, output.as_deref(), csv.as_deref()),
        Commands::Demand {
            market,
            input,
            output,
            csv,
        } => cmd_demand(&market, &input, output.as_deref(), csv.as_deref()),
        Commands::Calibrate {
            market,
            input,
            output,
        } => cmd_calibrate(&market, &input, output.as_deref()),
        Commands::Qa { data_dir, output } => cmd_qa(&data_dir, output.as_deref()),
        Commands::Bench { batch_size, output } => cmd_bench(batch_size, output.as_deref()),
    }
}

fn cmd_run_all(
    data_dir: &Path,
    output_dir: &Path,
    bench_batch_size: usize,
) -> Result<bool, String> {
    fs::create_dir_all(output_dir).map_err(|e| format!("create output dir failed: {e}"))?;

    let market_spec: MarketSnapshotSpec = read_json(&data_dir.join("sample_market.json"))?;
    let market = MarketSnapshot::from_spec(&market_spec).map_err(|e| e.to_string())?;
    let portfolio: Vec<PricingRequest> = read_json(&data_dir.join("sample_portfolio.json"))?;
    let issuance_req: BookBuildingRequest = read_json(&data_dir.join("sample_issuance.json"))?;
    let demand_req: DemandAnalysisRequest = read_json(&data_dir.join("sample_demand.json"))?;

    let pricer = PricingEngine::new();
    let valuations = pricer
        .price_batch(&portfolio, &market)
        .map_err(|e| e.to_string())?;

    let book_service = BookBuildingService::new();
    let book_res = book_service
        .optimize(&issuance_req, &market)
        .map_err(|e| e.to_string())?;
    let demand_res = DemandAnalysisService::new()
        .analyze(&demand_req, &market)
        .map_err(|e| e.to_string())?;

    let qa_report = run_qa_suite(&market, &portfolio, &valuations, &issuance_req, &book_res)
        .map_err(|e| e.to_string())?;
    let bench_report =
        yubi_engine::bench::run_benchmarks(bench_batch_size).map_err(|e| e.to_string())?;

    write_json(&output_dir.join("pricing_results.json"), &valuations)?;
    write_pricing_csv(&output_dir.join("pricing_summary.csv"), &valuations)?;
    write_json(&output_dir.join("bookbuild_result.json"), &book_res)?;
    write_bookbuild_csv(&output_dir.join("bookbuild_grid.csv"), &book_res)?;
    write_json(&output_dir.join("demand_analysis.json"), &demand_res)?;
    write_demand_csv(&output_dir.join("demand_scenarios.csv"), &demand_res)?;
    write_json(&output_dir.join("qa_report.json"), &qa_report)?;
    write_json(&output_dir.join("benchmark_report.json"), &bench_report)?;

    let summary = RunAllSummary {
        priced_bonds: valuations.len(),
        clearing_clean_price_pct: book_res.optimal_clearing.clearing_clean_price_pct,
        clearing_ytm: book_res.optimal_clearing.clearing_ytm,
        clearing_coverage_ratio: book_res.optimal_clearing.coverage_ratio,
        clearing_price_elasticity: book_res.optimal_clearing.price_elasticity_at_clearing,
        demand_base_expected_notional: demand_res.base.expected_demand_notional,
        demand_base_price_elasticity: demand_res.base.price_elasticity,
        qa_passed: qa_report.passed_checks,
        qa_total: qa_report.total_checks,
        batch_parallel_bonds_per_sec: bench_report.batch_scaling.parallel_bonds_per_sec,
        parallel_speedup: bench_report.batch_scaling.speedup_factor,
        price_only_million_single_thread_bonds_per_sec: bench_report
            .price_only_million_scaling
            .sequential_bonds_per_sec,
        price_only_million_parallel_bonds_per_sec: bench_report
            .price_only_million_scaling
            .parallel_bonds_per_sec,
    };
    write_json(&output_dir.join("run_summary.json"), &summary)?;

    print_run_all_report(
        &valuations,
        &book_res,
        &demand_res,
        &qa_report,
        &bench_report,
        output_dir,
    );
    Ok(qa_report.all_passed)
}

fn cmd_price(market_path: &Path, input_path: &Path, output: Option<&Path>) -> Result<bool, String> {
    let market_spec: MarketSnapshotSpec = read_json(market_path)?;
    let market = MarketSnapshot::from_spec(&market_spec).map_err(|e| e.to_string())?;
    let reqs: Vec<PricingRequest> = match read_json::<PortfolioInput>(input_path)? {
        PortfolioInput::Many(v) => v,
        PortfolioInput::Single(one) => vec![*one],
    };
    let pricer = PricingEngine::new();
    let vals = pricer
        .price_batch(&reqs, &market)
        .map_err(|e| e.to_string())?;

    if let Some(out_path) = output {
        write_json(out_path, &vals)?;
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&vals).map_err(|e| e.to_string())?
        );
    }
    Ok(true)
}

fn cmd_bookbuild(
    market_path: &Path,
    input_path: &Path,
    output: Option<&Path>,
    csv_path: Option<&Path>,
) -> Result<bool, String> {
    let market_spec: MarketSnapshotSpec = read_json(market_path)?;
    let market = MarketSnapshot::from_spec(&market_spec).map_err(|e| e.to_string())?;
    let req: BookBuildingRequest = read_json(input_path)?;
    let service = BookBuildingService::new();
    let res = service.optimize(&req, &market).map_err(|e| e.to_string())?;

    if let Some(csv_p) = csv_path {
        write_bookbuild_csv(csv_p, &res)?;
    }
    if let Some(out_path) = output {
        write_json(out_path, &res)?;
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
        );
    }
    Ok(true)
}

fn cmd_demand(
    market_path: &Path,
    input_path: &Path,
    output: Option<&Path>,
    csv_path: Option<&Path>,
) -> Result<bool, String> {
    let market_spec: MarketSnapshotSpec = read_json(market_path)?;
    let market = MarketSnapshot::from_spec(&market_spec).map_err(|e| e.to_string())?;
    let req: DemandAnalysisRequest = read_json(input_path)?;
    let res = DemandAnalysisService::new()
        .analyze(&req, &market)
        .map_err(|e| e.to_string())?;

    if let Some(csv_p) = csv_path {
        write_demand_csv(csv_p, &res)?;
    }
    if let Some(out_path) = output {
        write_json(out_path, &res)?;
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&res).map_err(|e| e.to_string())?
        );
    }
    Ok(true)
}

fn cmd_calibrate(
    market_path: &Path,
    input_path: &Path,
    output: Option<&Path>,
) -> Result<bool, String> {
    let market_spec: MarketSnapshotSpec = read_json(market_path)?;
    let market = MarketSnapshot::from_spec(&market_spec).map_err(|e| e.to_string())?;
    let input: CalibrationInput = read_json(input_path)?;
    let pricer = PricingEngine::new();

    let fair_ytm = if input.bond.benchmark_curve_id.is_some() {
        Some(
            pricer
                .price(
                    &PricingRequest {
                        bond: input.bond.clone(),
                        quote: yubi_engine::PricingInput::CurvePlusZSpreadBps(0.0),
                        settlement_date: input.settlement_date,
                    },
                    &market,
                )
                .map_err(|e| e.to_string())?
                .ytm,
        )
    } else {
        None
    };

    let bids = match (input.bids, input.synthetic) {
        (Some(b), _) => b,
        (None, Some(syn)) => {
            generate_synthetic_order_book(&syn, fair_ytm).map_err(|e| e.to_string())?
        }
        (None, None) => {
            return Err("calibration input must specify either 'bids' or 'synthetic'".to_string())
        }
    };

    let report: CalibratedDemandReport = calibrate_from_bids(
        &bids,
        &input.bond,
        &market,
        &pricer,
        &CalibrationParams {
            settlement_date: input.settlement_date,
            target: input.target,
            use_concession_over_fair_value: input.use_concession_over_fair_value,
            fair_value_ytm: fair_ytm,
        },
    )
    .map_err(|e| e.to_string())?;

    if let Some(out_path) = output {
        write_json(out_path, &report)?;
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    }
    Ok(true)
}

fn cmd_qa(data_dir: &Path, output: Option<&Path>) -> Result<bool, String> {
    let market_spec: MarketSnapshotSpec = read_json(&data_dir.join("sample_market.json"))?;
    let market = MarketSnapshot::from_spec(&market_spec).map_err(|e| e.to_string())?;
    let portfolio: Vec<PricingRequest> = read_json(&data_dir.join("sample_portfolio.json"))?;
    let issuance_req: BookBuildingRequest = read_json(&data_dir.join("sample_issuance.json"))?;

    let pricer = PricingEngine::new();
    let valuations = pricer
        .price_batch(&portfolio, &market)
        .map_err(|e| e.to_string())?;
    let book_res = BookBuildingService::new()
        .optimize(&issuance_req, &market)
        .map_err(|e| e.to_string())?;
    let report = run_qa_suite(&market, &portfolio, &valuations, &issuance_req, &book_res)
        .map_err(|e| e.to_string())?;

    if let Some(out_path) = output {
        write_json(out_path, &report)?;
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    }
    Ok(report.all_passed)
}

fn cmd_bench(batch_size: usize, output: Option<&Path>) -> Result<bool, String> {
    let report = yubi_engine::bench::run_benchmarks(batch_size).map_err(|e| e.to_string())?;
    if let Some(out_path) = output {
        write_json(out_path, &report)?;
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    }
    Ok(true)
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("failed to parse {}: {e}", path.display()))
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
    }
    let file =
        fs::File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    serde_json::to_writer_pretty(&mut writer, value)
        .map_err(|e| format!("failed to serialize {}: {e}", path.display()))?;
    writer
        .flush()
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn write_pricing_csv(path: &Path, vals: &[BondValuation]) -> Result<(), String> {
    let mut wtr = csv::Writer::from_path(path).map_err(|e| e.to_string())?;
    wtr.write_record([
        "bond_id",
        "currency",
        "settlement_date",
        "clean_price_pct",
        "accrued_interest_pct",
        "dirty_price_pct",
        "ytm_pct",
        "ytw_pct",
        "z_spread_bps",
        "mod_duration",
        "convexity",
        "dv01_per_100",
    ])
    .map_err(|e| e.to_string())?;

    for v in vals {
        wtr.write_record([
            v.bond_id.clone(),
            v.currency.clone(),
            v.settlement_date.to_string(),
            v.clean_price_pct.to_string(),
            v.accrued_interest_pct.to_string(),
            v.dirty_price_pct.to_string(),
            format!("{:.6}", v.ytm * 100.0),
            format!("{:.6}", v.ytw * 100.0),
            v.z_spread_bps
                .map(|z| format!("{z:.3}"))
                .unwrap_or_default(),
            format!("{:.6}", v.modified_duration),
            format!("{:.6}", v.convexity),
            format!("{:.6}", v.dv01_per_100),
        ])
        .map_err(|e| e.to_string())?;
    }
    wtr.flush().map_err(|e| e.to_string())
}

fn write_bookbuild_csv(path: &Path, res: &BookBuildingResult) -> Result<(), String> {
    let mut wtr = csv::Writer::from_path(path).map_err(|e| e.to_string())?;
    wtr.write_record([
        "grid_index",
        "clean_price_pct",
        "dirty_price_pct",
        "ytm_pct",
        "z_spread_bps",
        "expected_demand",
        "coverage_ratio",
        "price_elasticity",
        "yield_semi_elasticity_per_bp",
        "expected_proceeds",
        "feasible",
        "objective_score",
    ])
    .map_err(|e| e.to_string())?;

    for pt in &res.grid_points {
        wtr.write_record([
            pt.grid_index.to_string(),
            pt.clean_price_pct.to_string(),
            pt.dirty_price_pct.to_string(),
            format!("{:.6}", pt.ytm * 100.0),
            pt.z_spread_bps
                .map(|z| format!("{z:.3}"))
                .unwrap_or_default(),
            pt.expected_demand_notional.to_string(),
            format!("{:.4}", pt.coverage_ratio),
            format!("{:.4}", pt.price_elasticity),
            format!("{:.6}", pt.yield_semi_elasticity_per_bp),
            pt.expected_proceeds.to_string(),
            pt.feasible.to_string(),
            format!("{:.4}", pt.objective_score),
        ])
        .map_err(|e| e.to_string())?;
    }
    wtr.flush().map_err(|e| e.to_string())
}

fn write_demand_csv(path: &Path, res: &DemandAnalysisResult) -> Result<(), String> {
    let mut wtr = csv::Writer::from_path(path).map_err(|e| e.to_string())?;
    wtr.write_record([
        "row_type",
        "yield_shock_bps",
        "clean_price_pct",
        "dirty_price_pct",
        "accrued_interest_pct",
        "ytm_pct",
        "expected_demand_notional",
        "demand_change_notional",
        "demand_change_pct",
        "clean_price_change_pct",
        "price_elasticity",
        "arc_price_elasticity",
        "yield_semi_elasticity_per_bp",
        "marginal_dq_dp",
    ])
    .map_err(|e| e.to_string())?;

    let base = &res.base;
    wtr.write_record([
        "base".to_string(),
        "0".to_string(),
        base.clean_price_pct.to_string(),
        base.dirty_price_pct.to_string(),
        base.accrued_interest_pct.to_string(),
        format!("{:.10}", base.ytm * 100.0),
        base.expected_demand_notional.to_string(),
        "0".to_string(),
        "0".to_string(),
        "0".to_string(),
        format!("{:.10}", base.price_elasticity),
        String::new(),
        format!("{:.10}", base.yield_semi_elasticity_per_bp),
        format!("{:.10}", base.marginal_dq_dp),
    ])
    .map_err(|e| e.to_string())?;

    for scenario in &res.scenarios {
        let point = &scenario.point;
        wtr.write_record([
            "scenario".to_string(),
            format!("{:.10}", scenario.yield_shock_bps),
            point.clean_price_pct.to_string(),
            point.dirty_price_pct.to_string(),
            point.accrued_interest_pct.to_string(),
            format!("{:.10}", point.ytm * 100.0),
            point.expected_demand_notional.to_string(),
            scenario.demand_change_notional.to_string(),
            scenario
                .demand_change_pct
                .map(|v| format!("{v:.10}"))
                .unwrap_or_default(),
            scenario
                .clean_price_change_pct
                .map(|v| format!("{v:.10}"))
                .unwrap_or_default(),
            format!("{:.10}", point.price_elasticity),
            scenario
                .arc_price_elasticity
                .map(|v| format!("{v:.10}"))
                .unwrap_or_default(),
            format!("{:.10}", point.yield_semi_elasticity_per_bp),
            format!("{:.10}", point.marginal_dq_dp),
        ])
        .map_err(|e| e.to_string())?;
    }
    wtr.flush().map_err(|e| e.to_string())
}

fn print_run_all_report(
    vals: &[BondValuation],
    book: &BookBuildingResult,
    demand: &DemandAnalysisResult,
    qa: &yubi_engine::QaReport,
    bench: &yubi_engine::BenchmarkReport,
    output_dir: &Path,
) {
    println!("==============================================================================");
    println!(" YUBI DETERMINISTIC BOND PRICING & PRIMARY BOOK-BUILDING ENGINE (RUST)");
    println!("==============================================================================");
    println!(
        "\n[1] Sample Portfolio Pricing ({} instruments)",
        vals.len()
    );
    println!(
        "{:<24} {:>10} {:>10} {:>10} {:>9} {:>9} {:>8}",
        "Bond ID", "Clean(%)", "Accr(%)", "Dirty(%)", "YTM(%)", "YTW(%)", "ModDur"
    );
    for v in vals {
        println!(
            "{:<24} {:>10} {:>10} {:>10} {:>9.4} {:>9.4} {:>8.4}",
            v.bond_id,
            v.clean_price_pct,
            v.accrued_interest_pct,
            v.dirty_price_pct,
            v.ytm * 100.0,
            v.ytw * 100.0,
            v.modified_duration
        );
    }

    println!(
        "\n[2] Primary-Market Book-Building & Price Elasticity ({})",
        book.bond_id
    );
    println!("  Demand Model      : {}", book.demand_model_name);
    if let Some(fv_y) = book.fair_value_ytm {
        println!(
            "  Benchmark Fair Val: Clean = {}% | YTM = {:.4}%",
            book.fair_value_clean_price_pct
                .map(|d| d.to_string())
                .unwrap_or_default(),
            fv_y * 100.0
        );
    }
    if let Some(cal) = &book.calibration_report {
        println!(
            "  Calibration Fit   : R^2 = {:.5} | RMSE = {:.2} | MAE = {:.2} (n={})",
            cal.r_squared, cal.rmse_notional, cal.mae_notional, cal.num_observations
        );
    }
    let clr = &book.optimal_clearing;
    println!(
        "  Optimal Clearing  : Clean = {}% | Dirty = {}% | YTM = {:.4}% | Concession = {} bps",
        clr.clearing_clean_price_pct,
        clr.clearing_dirty_price_pct,
        clr.clearing_ytm * 100.0,
        clr.concession_over_fair_bps
            .map(|c| format!("{c:+.2}"))
            .unwrap_or_else(|| "N/A".to_string())
    );
    println!(
        "  Book Coverage     : Demand = {} / Target = {} ({:.2}x) | Pro-Rata Alloc = {:.2}%",
        clr.expected_demand_notional,
        clr.target_issue_size,
        clr.coverage_ratio,
        clr.pro_rata_allocation_ratio * 100.0
    );
    println!(
        "  Elasticity @ Clear: Price Elasticity = {:.4} | Yield Semi-Elas = {:.4}%/bp | Proceeds = {}",
        clr.price_elasticity_at_clearing,
        clr.yield_semi_elasticity_per_bp * 100.0,
        clr.expected_proceeds
    );

    println!(
        "\n[3] Standalone Demand Elasticity & Yield Scenarios ({})",
        demand.bond_id
    );
    println!("  Demand Model      : {}", demand.demand_model_name);
    println!(
        "  Base Point        : Clean = {}% | YTM = {:.4}% | Demand = {}",
        demand.base.clean_price_pct,
        demand.base.ytm * 100.0,
        demand.base.expected_demand_notional
    );
    println!(
        "  Base Sensitivities: Price Elasticity = {:.4} | Yield Semi-Elas = {:.6}%/bp | dQ/dP = {:.4}",
        demand.base.price_elasticity,
        demand.base.yield_semi_elasticity_per_bp * 100.0,
        demand.base.marginal_dq_dp
    );
    println!(
        "  Scenario Curve    : {} ordered shocks | FD step = {} bps | FD elasticity error = {}",
        demand.scenarios.len(),
        demand.finite_difference_check.step_bps,
        demand
            .finite_difference_check
            .price_elasticity_abs_error
            .map(|e| format!("{e:.6e}"))
            .unwrap_or_else(|| "N/A".to_string())
    );

    println!(
        "\n[4] Automated Invariant Verification ({}/{})",
        qa.passed_checks, qa.total_checks
    );
    for c in &qa.checks {
        let tag = if c.passed { "PASS" } else { "FAIL" };
        println!(
            "  [{tag}] {:<36} max_err={:<10.2e} ({})",
            c.name, c.max_observed_error, c.details
        );
    }

    println!(
        "\n[5] Performance Benchmarks (os={}, arch={}, threads={}, profile={})",
        bench.environment.os,
        bench.environment.arch,
        bench.environment.rayon_threads,
        bench.environment.opt_profile
    );
    for b in &bench.latency_benchmarks {
        println!(
            "  {:<58} p50={:>7.2}us  p95={:>7.2}us  p99={:>7.2}us  tput={:>9.1}/s",
            b.workload, b.p50_us, b.p95_us, b.p99_us, b.throughput_ops_per_sec
        );
    }
    let bs = &bench.batch_scaling;
    println!(
        "  Batch {} Bonds: seq={:.2}ms ({:.0}/s) | par({}t)={:.2}ms ({:.0}/s) | speedup={:.2}x",
        bs.batch_size,
        bs.sequential_ms,
        bs.sequential_bonds_per_sec,
        bs.threads,
        bs.parallel_ms,
        bs.parallel_bonds_per_sec,
        bs.speedup_factor
    );
    let compact = &bench.price_only_million_scaling;
    println!(
        "  Price-only {} Quotes: seq={:.2}ms ({:.0}/s) | par({}t)={:.2}ms ({:.0}/s) | speedup={:.2}x",
        compact.batch_size,
        compact.sequential_ms,
        compact.sequential_bonds_per_sec,
        compact.threads,
        compact.parallel_ms,
        compact.parallel_bonds_per_sec,
        compact.speedup_factor
    );
    println!("\nArtifacts written to: {}", output_dir.display());
}
