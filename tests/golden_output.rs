use yubi_engine::{
    BookBuildingRequest, BookBuildingService, DemandAnalysisRequest, DemandAnalysisService,
    MarketSnapshot, MarketSnapshotSpec, PricingEngine, PricingRequest,
};

fn assert_json_matches<T: serde::Serialize>(actual: &T, expected: &str) {
    let actual = serde_json::to_string_pretty(actual).unwrap();
    assert_eq!(actual, expected.trim_end());
}

#[test]
fn sample_outputs_match_checked_in_golden_files() {
    let market_spec: MarketSnapshotSpec =
        serde_json::from_str(include_str!("../data/sample_market.json")).unwrap();
    let market = MarketSnapshot::from_spec(&market_spec).unwrap();
    let portfolio: Vec<PricingRequest> =
        serde_json::from_str(include_str!("../data/sample_portfolio.json")).unwrap();
    let pricing = PricingEngine::new()
        .price_batch(&portfolio, &market)
        .unwrap();
    assert_json_matches(&pricing, include_str!("golden/sample_pricing.json"));

    let issuance: BookBuildingRequest =
        serde_json::from_str(include_str!("../data/sample_issuance.json")).unwrap();
    let book = BookBuildingService::new()
        .optimize(&issuance, &market)
        .unwrap();
    assert_json_matches(&book, include_str!("golden/sample_bookbuild.json"));

    let demand_request: DemandAnalysisRequest =
        serde_json::from_str(include_str!("../data/sample_demand.json")).unwrap();
    let demand = DemandAnalysisService::new()
        .analyze(&demand_request, &market)
        .unwrap();
    assert_json_matches(&demand, include_str!("golden/sample_demand.json"));
}
