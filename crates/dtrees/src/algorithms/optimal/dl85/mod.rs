use crate::algorithms::common::errors::{ErrorWrapper, NodeData};
use crate::algorithms::common::heuristics::Heuristic;
use crate::algorithms::common::types::{
    BranchingChoice, BranchingPolicy, FitError, NodeDataType, RuleType, SearchResult,
    SearchStatistics,
};
use crate::algorithms::optimal::depth2::OptimalDepth2Tree;
use crate::algorithms::optimal::dl85::config::DL85Config;
use crate::algorithms::optimal::rules::common::{SimilarityLowerBoundRule, TimeLimitRule};
use crate::algorithms::optimal::rules::{
    DiscrepancyRule, GainRule, Rule, RuleContext, RuleManager,
};
use crate::algorithms::optimal::Reason;
use crate::algorithms::TreeSearchAlgorithm;
use crate::caching::{CacheEntry, CacheKey, Caching, Index, SearchPath, EXACT};
use crate::cover::similarities::SimilarityCover;
use crate::cover::Cover;
use crate::globals::{attribute, float_is_null, item};
use crate::tree::{NodeInfos, Tree, TreeNode};

mod builder;
pub mod config;

pub use builder::DL85Builder;

/// DL8.5: optimal decision trees over binary features by dynamic programming
/// with branch-and-bound and a cache of subproblems.
///
/// A subproblem is the set of instances reaching a node, identified by the
/// itemset of tests on the path to it. The search explores features at each
/// node, prunes children with the upper bound left by their sibling, and
/// caches every solved subproblem so it is solved once.
///
/// The search is also anytime. Relaxable search rules (see
/// [`rules`](crate::algorithms::optimal::rules)) restrict each pass, and the
/// search restarts with widened budgets until a pass completes, which proves
/// the tree optimal.
///
/// Aglin, Nijssen and Schaus, *Learning Optimal Decision Trees Using Caching
/// Branch-and-Bound Search* (AAAI 2020). Build one with [`DL85Builder`].
pub struct DL85<C, D, E, H>
where
    C: Caching + ?Sized,
    D: OptimalDepth2Tree + ?Sized,
    E: ErrorWrapper + ?Sized,
    H: Heuristic + ?Sized,
{
    config: DL85Config,
    cache: Box<C>,
    error_fn: Box<E>,
    depth2_search: Box<D>,
    heuristic_fn: Box<H>,
    search_rules: RuleManager,
    node_rules: RuleManager,
    time_rule: TimeLimitRule,
    similarity_rule: SimilarityLowerBoundRule,
    statistics: SearchStatistics,
    tree: Tree,
    root_candidates: Vec<usize>,
    gain_gap: f64,
    incumbents: Vec<(f64, f64)>,
}

impl<C, D, E, H> TreeSearchAlgorithm for DL85<C, D, E, H>
where
    C: Caching + ?Sized,
    D: OptimalDepth2Tree + ?Sized,
    E: ErrorWrapper + ?Sized,
    H: Heuristic + ?Sized,
{
    /// Runs passes until one completes or the time limit is reached.
    fn fit(&mut self, cover: &mut Cover) -> Result<(), FitError> {
        let mut result = SearchResult {
            reason: Reason::RuleReason,
            ..Default::default()
        };

        while result.reason == Reason::RuleReason && !self.time_rule.exhausted() {
            result = self.partial_fit(cover);
        }
        Ok(())
    }

    fn tree(&self) -> &Tree {
        &self.tree
    }
}

impl<C, D, E, H> DL85<C, D, E, H>
where
    C: Caching + ?Sized,
    D: OptimalDepth2Tree + ?Sized,
    E: ErrorWrapper + ?Sized,
    H: Heuristic + ?Sized,
{
    /// Assembles a search from its parts. Prefer [`DL85Builder`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: DL85Config,
        cache: Box<C>,
        depth2_search: Box<D>,
        error_fn: Box<E>,
        heuristic_fn: Box<H>,
        node_rules: RuleManager,
        search_rules: RuleManager,
        time_rule: TimeLimitRule,
    ) -> Self {
        Self {
            config,
            cache,
            error_fn,
            depth2_search,
            heuristic_fn,
            search_rules,
            node_rules,
            time_rule,
            similarity_rule: SimilarityLowerBoundRule::new(),
            statistics: SearchStatistics::default(),
            tree: Tree::default(),
            root_candidates: vec![],
            gain_gap: 0.0,
            incumbents: vec![],
        }
    }

    /// The configuration of the search.
    pub fn config(&self) -> DL85Config {
        self.config
    }

    /// Runs one pass of the search and rebuilds the tree.
    ///
    /// The first call initialises the cache and the rules. When the result's
    /// reason is [`Reason::RuleReason`], a rule cut the pass short and the
    /// rules are relaxed for the next one; any other reason means the search
    /// is over.
    pub fn partial_fit(&mut self, cover: &mut Cover) -> SearchResult {
        self.statistics.increment_restarts();

        let mut root_context = RuleContext::default();

        if self.statistics.restarts() <= 1 {
            self.cache.init();
            self.statistics.num_attributes = cover.num_attributes;
            self.statistics.num_samples = cover.count();

            if let Some(discrepancy_rule) = self.search_rules.get_rule_mut::<DiscrepancyRule>() {
                discrepancy_rule.update_to_true_limit(
                    self.statistics.num_attributes,
                    self.config.base.max_depth,
                );
            }

            let (error, label) = self.compute_leaf_error(cover);
            self.cache.update_root().map(|updater| {
                updater
                    .leaf_error(error)
                    .output(label)
                    .size(self.statistics.num_samples)
            });

            let mut candidates =
                self.get_candidates(cover, self.config.base.min_support, None, None);
            self.heuristic_fn.compute(cover, &mut candidates);
            self.root_candidates = candidates;

            let bound = <f64>::min(error, self.config.base.max_error);

            let branch_item = usize::MAX;
            root_context.item(branch_item);
            root_context.position(0);
            root_context.discrepancy(0);
            root_context.upper_bound(bound);
            root_context.error(bound);

            self.time_rule.activate();
            self.node_rules.activate_all();
            self.search_rules.activate_all();
            if self.config.use_similarity_lb() {
                self.similarity_rule.activate();
            }
        } else {
            // Keep `max_error` as bound when the previous pass found no tree.
            let bound = <f64>::min(self.statistics.tree_error, self.config.base.max_error);
            root_context.upper_bound(bound);
            root_context.error(bound);
        }
        let root_index = self.cache.root_index();
        let node_ub = self
            .cache
            .root()
            .map_or(f64::INFINITY, |node| node.upper_bound());

        root_context.node_upper_bound(node_ub);
        root_context.leaf_error(
            self.cache
                .root()
                .map_or(f64::INFINITY, |node| node.leaf_error()),
        );
        root_context.support(self.statistics.num_samples);

        let mut similarity = SimilarityCover::default();
        let mut search_path = SearchPath::new();
        let candidates = std::mem::take(&mut self.root_candidates);

        let mut result = self.recursive_search(
            cover,
            &mut search_path,
            &candidates,
            0,
            usize::MAX,
            root_index,
            true,
            &mut similarity,
            &mut root_context,
        );

        self.root_candidates = candidates;

        if self.statistics.restarts() <= 1 || self.gain_gap <= 0.0 {
            if let Some(gain_rule) = self.search_rules.get_rule_mut::<GainRule>() {
                gain_rule.update_gap_delta(self.gain_gap);
            }
        }

        if result.reason == Reason::RuleReason {
            self.node_rules.relax_all();
            self.search_rules.relax_all();
        }

        if !self.node_rules.is_active() && !self.search_rules.is_active() {
            result.reason = Reason::Done;
        }

        self.statistics.duration = self.time_rule.elapsed_seconds();
        self.statistics.cache_size = self.cache.size();
        self.statistics.tree_error = self.build_solution_tree(cover).unwrap_or(result.error);
        result
    }

    /// Searches the best subtree for the node reached by `parent_item`.
    /// `intersected` tells whether `cover` is already on the node's instances.
    #[allow(clippy::too_many_arguments)]
    fn recursive_search(
        &mut self,
        cover: &mut Cover,
        path: &mut SearchPath,
        candidates: &[usize],
        depth: usize,
        parent_item: usize,
        parent_index: Index,
        intersected: bool,
        similarity: &mut SimilarityCover,
        parent_context: &mut RuleContext,
    ) -> SearchResult {
        self.statistics.increment_search_space();

        let mut subtree_upper_bound = parent_context.upper_bound;
        let parent_key = parent_index.to_cache_key();
        let result = self.evaluate(parent_context, &parent_key, RuleType::Node);

        if !result.0 {
            return SearchResult {
                error: result.2,
                has_intersected: intersected,
                reason: result.1,
            };
        }

        if !intersected {
            cover.branch_on(parent_item);
        }

        if self.config.use_similarity_lb() {
            let similarity = similarity.compute_similarity(cover.sparse());
            parent_context.node_lower_bound = similarity.max(parent_context.node_lower_bound);
            let result = self.evaluate_node(parent_context, &parent_key, RuleType::Similarity);
            if !result.0 {
                return SearchResult {
                    error: result.2,
                    has_intersected: true,
                    reason: result.1,
                };
            }
        }

        let mut node_candidates = self.get_candidates(
            cover,
            self.config.base.min_support,
            Some(candidates),
            Some(attribute(parent_item)),
        );

        if node_candidates.is_empty() {
            let error = self
                .cache
                .update_node(&parent_key)
                .map_or(f64::INFINITY, |updater| {
                    updater.leaf().upper_bound(EXACT).optimal().get_error()
                });
            return SearchResult {
                error,
                has_intersected: true,
                reason: Reason::NoCandidates,
            };
        }

        if self.config.use_depth2_optimization() && self.config.base.max_depth - depth <= 2 {
            let result = self.apply_specialized_depth2_search(
                cover,
                &node_candidates,
                parent_index,
                subtree_upper_bound,
                path,
                self.config.base.max_depth - depth,
            );

            match result {
                Err(_) => {}
                Ok(search_result) => return search_result,
            }
        }

        // A tree must also beat the best one found so far for the node.
        if let Some(node) = self.cache.node(&parent_key) {
            subtree_upper_bound = subtree_upper_bound.min(node.error());
        }

        let mut scores = vec![];
        if self.config.always_sort {
            scores = self.heuristic_fn.compute(cover, &mut node_candidates);
        }

        let mut subtree_similarity_data = SimilarityCover::default();
        let mut min_lower_bound = <f64>::INFINITY;

        let mut rule_pruned = false;
        for (position, &child) in node_candidates.iter().enumerate() {
            let mut branch_context = RuleContext::default();
            branch_context.discrepancy(parent_context.discrepancy + position);
            branch_context.position(position);

            if scores.len() > 1 {
                branch_context.gain(parent_context.gain + (scores[0] - scores[position]));
                if self.gain_gap <= 0.0
                    || (self.statistics.restarts() <= 1 && branch_context.gain < self.gain_gap)
                {
                    self.gain_gap = branch_context.gain;
                }
            }

            let search_result = self.evaluate_node(&branch_context, &parent_key, RuleType::Search);

            if !search_result.0 {
                return SearchResult {
                    error: search_result.2,
                    has_intersected: true,
                    reason: search_result.1,
                };
            }

            let (first_branch, first_lb, second_lb) =
                self.determine_branch_strategy(child, path, cover, &subtree_similarity_data);
            branch_context.depth(depth + 1);
            let branch_item = item(child, first_branch);
            branch_context.item(branch_item);
            branch_context.node_lower_bound(first_lb);
            branch_context.upper_bound(subtree_upper_bound);

            let (first_result, branch_key) = self.process_branch(
                cover,
                path,
                &mut branch_context,
                &mut subtree_similarity_data,
                &node_candidates,
                depth,
            );

            rule_pruned |= first_result.reason == Reason::RuleReason;
            let first_lb = self.known_lower_bound(&branch_key);

            // The second branch only has what the first one left of the
            // upper bound; if that cannot cover its lower bound, skip it.
            if first_result.error >= subtree_upper_bound - second_lb {
                min_lower_bound = min_lower_bound.min(first_lb + second_lb);
                self.statistics.increment_sibling_pruning();
                continue;
            }

            let mut branch_context = RuleContext::default();
            let right_ub = subtree_upper_bound - first_result.error;
            let branch_item = item(child, 1 - first_branch);
            branch_context.item(branch_item);
            branch_context.depth(depth + 1);
            branch_context.position(position);
            branch_context.discrepancy(parent_context.discrepancy + position);
            branch_context.node_lower_bound(second_lb);
            branch_context.upper_bound(right_ub);

            let (second_result, second_key) = self.process_branch(
                cover,
                path,
                &mut branch_context,
                &mut subtree_similarity_data,
                &node_candidates,
                depth,
            );

            rule_pruned |= second_result.reason == Reason::RuleReason;

            let subtree_error = first_result.error + second_result.error;
            if subtree_error < subtree_upper_bound {
                subtree_upper_bound = subtree_error;
                if depth == 0 {
                    self.incumbents
                        .push((self.time_rule.elapsed_seconds(), subtree_error));
                }
                let optimal = self
                    .cache
                    .update_node(&parent_key)
                    .is_some_and(|mut updater| {
                        updater = updater.error(subtree_error).test(child);

                        if float_is_null(updater.get_lower_bound() - subtree_error) {
                            updater.upper_bound(EXACT).optimal();
                            return true;
                        }
                        false
                    });

                if optimal {
                    return SearchResult {
                        error: subtree_error,
                        has_intersected: true,
                        reason: Reason::Done,
                    };
                }
            } else {
                min_lower_bound =
                    min_lower_bound.min(first_lb + self.known_lower_bound(&second_key));
            }
        }

        let error = self
            .cache
            .update_node(&parent_key)
            .map_or(f64::INFINITY, |mut updater| {
                if rule_pruned {
                    return updater.upper_bound(f64::INFINITY).get_error();
                }
                updater = updater.optimal().upper_bound(parent_context.upper_bound);
                let error = updater.get_error();
                if error.is_infinite() {
                    let lb = updater
                        .get_lower_bound()
                        .max(min_lower_bound.max(parent_context.upper_bound));
                    updater.lower_bound(lb);
                }
                error
            });

        SearchResult {
            error,
            has_intersected: true,
            reason: if rule_pruned {
                Reason::RuleReason
            } else {
                Reason::Done
            },
        }
    }

    /// Branches on `branch_context.item`, looks the child up in the cache
    /// (seeding it when new), searches it and backtracks.
    fn process_branch(
        &mut self,
        cover: &mut Cover,
        path: &mut SearchPath,
        branch_context: &mut RuleContext,
        similarity_cover: &mut SimilarityCover,
        candidates: &[usize],
        current_depth: usize,
    ) -> (SearchResult, CacheKey) {
        path.push(branch_context.item);
        let mut size = self
            .cache
            .keyed_by_cover()
            .then(|| cover.branch_on(branch_context.item));
        let branch_index = self.cache.insert(&path.to_sorted_vec(), cover);
        let branch_key = branch_index.to_cache_key();

        if branch_index.is_new() {
            let size = *size.get_or_insert_with(|| cover.branch_on(branch_context.item));
            branch_context.support(size);
            let error = self.compute_leaf_error(cover);
            branch_context.leaf_error(error.0);
            branch_context.node_upper_bound(f64::INFINITY);

            self.cache.update_node(&branch_key).map(|updater| {
                updater
                    .leaf_error(error.0)
                    .output(error.1)
                    .lower_bound(branch_context.node_lower_bound)
                    .size(size)
            });
        } else {
            self.statistics.increment_cache_hits();
            if let Some(node) = self.cache.node(&branch_key) {
                branch_context.error(node.error());
                branch_context.support(node.size());
                branch_context.node_upper_bound(node.upper_bound());
                branch_context.leaf_error(node.leaf_error())
            }
        }
        let first_result = self.recursive_search(
            cover,
            path,
            candidates,
            current_depth + 1,
            branch_context.item,
            branch_index,
            size.is_some(),
            similarity_cover,
            branch_context,
        );

        self.backtrack(
            cover,
            path,
            branch_index,
            &branch_context.item,
            &first_result,
            similarity_cover,
        );

        (first_result, branch_key)
    }

    /// Evaluates the time limit, then the rules of `rule_type`. Returns
    /// `(continue, reason, best error of the node)`.
    fn evaluate(
        &mut self,
        context: &RuleContext,
        key: &CacheKey,
        rule_type: RuleType,
    ) -> (bool, Reason, f64) {
        let time_result = self.evaluate_node(context, key, RuleType::Time);
        if !time_result.0 {
            return time_result;
        }
        self.evaluate_node(context, key, rule_type)
    }

    /// Evaluates one set of rules and applies its decision to the cached node.
    fn evaluate_node(
        &mut self,
        context: &RuleContext,
        key: &CacheKey,
        rule_type: RuleType,
    ) -> (bool, Reason, f64) {
        let result = match rule_type {
            RuleType::Node => self.node_rules.evaluate(context),
            RuleType::Search => self.search_rules.evaluate(context),
            RuleType::Time => self.time_rule.evaluate(context),
            RuleType::Similarity => self.similarity_rule.evaluate(context),
        };

        let mut error = f64::INFINITY;
        if let Some(mut updater) = self.cache.update_node(key) {
            if let Some(bound) = result.modified_bound {
                updater = updater.upper_bound(bound);
            }

            if result.optimal.unwrap_or(false) {
                updater = updater.optimal();
            }

            if result.leaf.unwrap_or(false) {
                updater = updater.leaf();
            }

            if rule_type == RuleType::Similarity {
                updater = updater.lower_bound(context.node_lower_bound)
            }
            error = updater.get_error();
        }

        (result.continue_search, result.reason, error)
    }

    /// `(error, prediction)` of the current node as a leaf, from its class
    /// counts, its instance ids or the fields chosen, depending on the
    /// configuration.
    fn compute_leaf_error(&self, cover: &mut Cover) -> (f64, f64) {
        match self.config.data_type {
            NodeDataType::ClassesSupport => self.error_fn.compute(&cover.labels_count()),
            NodeDataType::Tids => self.error_fn.compute(&cover.to_vec()),
            NodeDataType::Fields(fields) => {
                self.error_fn.compute_node(&NodeData::of(cover, fields))
            }
        }
    }

    /// `(seconds, error)` of every improvement of the tree at the root, in
    /// the order they were found.
    pub fn incumbents(&self) -> &[(f64, f64)] {
        &self.incumbents
    }

    /// The cache of subproblems, with the bounds the search stored.
    pub fn cache(&self) -> &C {
        &self.cache
    }

    /// Counters of the search.
    pub fn statistics(&self) -> &SearchStatistics {
        &self.statistics
    }

    /// Seconds since the search started.
    pub fn elapsed_seconds(&self) -> f64 {
        self.time_rule.elapsed_seconds()
    }

    /// Whether the time limit is reached.
    pub fn time_is_exhausted(&self) -> bool {
        self.time_rule.exhausted()
    }

    /// Chooses which branch of `attribute` to search first, and the lower
    /// bounds of both. With dynamic branching, the branch with the higher
    /// known lower bound goes first, so it leaves a tighter bound for the
    /// other one.
    fn determine_branch_strategy(
        &self,
        attribute: usize,
        path: &mut SearchPath,
        cover: &mut Cover,
        similarity: &SimilarityCover,
    ) -> BranchingChoice {
        let mut branch_first = 0;
        let mut bounds = [0.0, 0.0];

        match self.config.branching_policy {
            BranchingPolicy::Default => {}
            BranchingPolicy::Dynamic => {
                bounds = self.get_cached_branch_bounds(attribute, path, cover);
                if self.config.use_similarity_lb() {
                    self.enhance_bounds_with_similarity(&mut bounds, attribute, cover, similarity);
                }
                branch_first = (bounds[1] > bounds[0]) as usize;
            }
        }

        let first_bound = bounds[branch_first];
        let second_bound = bounds[1 - branch_first];

        (branch_first, first_bound, second_bound)
    }

    /// Lower bounds of both branches of `attribute` from the cache: the error
    /// of a solved branch, the recorded lower bound otherwise.
    fn get_cached_branch_bounds(
        &self,
        attribute: usize,
        path: &mut SearchPath,
        cover: &mut Cover,
    ) -> [f64; 2] {
        let keyed_by_cover = self.cache.keyed_by_cover();
        let mut bounds = [0.0; 2];
        for (branch, lb) in bounds.iter_mut().enumerate() {
            let branch_item = item(attribute, branch);
            path.push(branch_item);
            if keyed_by_cover {
                cover.branch_on(branch_item);
            }
            *lb = self
                .cache
                .find(&path.to_sorted_vec(), cover)
                .map_or(0.0, |node| node.known_lower_bound());
            if keyed_by_cover {
                cover.backtrack();
            }
            path.remove(&branch_item)
        }
        bounds
    }

    /// The best proven lower bound of a cached subproblem, 0 if unknown.
    fn known_lower_bound(&self, key: &CacheKey) -> f64 {
        self.cache
            .node(key)
            .map_or(0.0, |node| node.known_lower_bound())
    }

    /// Raises the branch lower bounds with the similarity bound.
    fn enhance_bounds_with_similarity(
        &self,
        bounds: &mut [f64; 2],
        attribute: usize,
        cover: &mut Cover,
        similarity: &SimilarityCover,
    ) {
        for (branch, lb) in bounds.iter_mut().enumerate() {
            let branch_item = item(attribute, branch);
            cover.branch_on(branch_item);
            let similarity_lb = similarity.compute_similarity(cover.sparse());
            *lb = lb.max(similarity_lb);
            cover.backtrack()
        }
    }

    /// Undoes the branching on `item`, recording the child for the similarity
    /// bound when it was cut by its lower bound.
    fn backtrack(
        &mut self,
        cover: &mut Cover,
        path: &mut SearchPath,
        index: Index,
        item: &usize,
        search_result: &SearchResult,
        similarity: &mut SimilarityCover,
    ) {
        if !search_result.has_intersected {
            cover.branch_on(*item);
        }

        if self.config.use_similarity_lb() && search_result.reason == Reason::LowerBoundConstrained
        {
            let key = index.to_cache_key();
            if let Some(node) = self.cache.node(&key) {
                similarity.update(cover.sparse(), node.lower_bound())
            }
        }
        cover.backtrack();
        path.remove(item);
    }

    /// Solves the node with the depth-2 solver and caches the tree it returns.
    fn apply_specialized_depth2_search(
        &mut self,
        cover: &mut Cover,
        _candidates: &[usize],
        parent_index: Index,
        upper_bound: f64,
        path: &mut SearchPath,
        depth: usize,
    ) -> Result<SearchResult, FitError> {
        let key = parent_index.to_cache_key();
        if let Some(node) = self.cache.node(&key) {
            if upper_bound < node.lower_bound() {
                return Ok(SearchResult {
                    error: node.error(),
                    has_intersected: true,
                    reason: Reason::LowerBoundConstrained,
                });
            }
        }
        let tree_result = self
            .depth2_search
            .fit(self.config.base.min_support, depth, cover, None);
        match tree_result {
            Err(err) => Err(err),
            Ok(tree) => {
                let error = tree.root_error();
                self.cache_depth2_tree(cover, path, parent_index, &tree, tree.get_root_index());

                Ok(SearchResult {
                    error,
                    has_intersected: true,
                    reason: Reason::FromSpecializedAlgorithm,
                })
            }
        }
    }

    /// Stores every node of a depth-2 tree in the cache, as solved. The nodes
    /// below the root get their own leaf error and prediction, from `cover`.
    fn cache_depth2_tree(
        &mut self,
        cover: &mut Cover,
        path: &mut SearchPath,
        index: Index,
        tree: &Tree,
        tree_index: usize,
    ) {
        let key = index.to_cache_key();
        let error = tree.node_error(tree_index);
        let Some(test) = tree.node_test(tree_index) else {
            self.cache
                .update_node(&key)
                .map(|updater| updater.leaf().upper_bound(EXACT).optimal());
            return;
        };
        self.cache
            .update_node(&key)
            .map(|updater| updater.error(error).test(test).upper_bound(EXACT).optimal());

        let (left, right) = tree.node_children(tree_index);
        for (branch, tree_branch_index) in [left, right].into_iter().enumerate() {
            let branch_item = item(test, branch);
            path.push(branch_item);
            let size = cover.branch_on(branch_item);
            let (leaf_error, label) = self.compute_leaf_error(cover);
            let branch_index = self.cache.insert(&path.to_sorted_vec(), cover);
            self.cache
                .update_node(&branch_index.to_cache_key())
                .map(|updater| updater.leaf_error(leaf_error).output(label).size(size));
            self.cache_depth2_tree(cover, path, branch_index, tree, tree_branch_index);
            cover.backtrack();
            path.remove(&branch_item);
        }
    }

    /// Converts a cache entry into the content of a tree node.
    pub fn cache_entry_to_tree_entry(&self, cache_entry: &CacheEntry) -> NodeInfos {
        NodeInfos {
            error: cache_entry.error(),
            out: if cache_entry.is_leaf() {
                Some(cache_entry.out())
            } else {
                None
            },
            test: if cache_entry.is_leaf() {
                None
            } else {
                Some(cache_entry.test())
            },
            metric: None,
        }
    }

    /// Rebuilds the best tree from the cache, starting at the root, and
    /// returns its error, summed over its leaves.
    fn build_solution_tree(&mut self, cover: &mut Cover) -> Option<f64> {
        let mut tree = Tree::default();
        let mut path = SearchPath::new();
        let mut error = None;
        if let Some(cache_root) = self.cache.root() {
            // The search only records trees that beat the root as a leaf. When
            // none does (e.g. a single class), the root keeps an infinite error
            // and the leaf is the answer, if within `max_error`.
            let unsolved = cache_root.error().is_infinite() && !cache_root.is_leaf();
            if unsolved && cache_root.leaf_error() < self.config.base.max_error {
                tree.add_root(TreeNode::new(NodeInfos {
                    test: None,
                    error: cache_root.leaf_error(),
                    metric: None,
                    out: Some(cache_root.out()),
                }));
                error = Some(cache_root.leaf_error());
            } else {
                let tree_entry = self.cache_entry_to_tree_entry(cache_root);
                let root = tree.add_root(TreeNode::new(tree_entry));
                error =
                    Some(self.build_tree_branches(cache_root, &mut path, cover, &mut tree, root));
            }
        }
        self.tree = tree;
        error
    }

    /// Adds the subtree of `node` below the tree node at `index`, and returns
    /// its error. `cover` is on the instances of `node`.
    fn build_tree_branches(
        &self,
        node: &CacheEntry,
        path: &mut SearchPath,
        cover: &mut Cover,
        tree: &mut Tree,
        index: usize,
    ) -> f64 {
        if node.is_leaf() || !node.has_valid_test() {
            return node.error();
        }

        let mut error = 0.0;
        for branch in 0..2 {
            let branch_item = item(node.test(), branch);
            path.push(branch_item);
            cover.branch_on(branch_item);
            if let Some(child) = self.cache.find(&path.to_sorted_vec(), cover) {
                let child_entry = self.cache_entry_to_tree_entry(child);
                let child_index = tree.add_node(index, branch == 0, TreeNode::new(child_entry));
                error += self.build_tree_branches(child, path, cover, tree, child_index);
            }
            cover.backtrack();
            path.remove(&branch_item);
        }
        tree.update_node(index).map(|updater| updater.error(error));
        error
    }
}

#[cfg(test)]
mod dl85_test {
    use crate::algorithms::common::errors::NativeError;
    use crate::algorithms::common::heuristics::NoHeuristic;
    use crate::algorithms::common::types::OptimalDepth2Policy;
    use crate::algorithms::optimal::depth2::ErrorMinimizer;
    use crate::algorithms::optimal::dl85::DL85Builder;
    use crate::algorithms::TreeSearchAlgorithm;
    use crate::caching::Trie;
    use crate::reader::data_reader::DataReader;
    use std::path::Path;

    #[test]
    fn run() -> Result<(), Box<dyn std::error::Error>> {
        let reader = DataReader::default();
        let path = Path::new("test_data/anneal.txt");
        let mut cover = reader.read_file(path)?;

        let error_fn = Box::<NativeError>::default();

        let depth2 = Box::new(ErrorMinimizer::new(error_fn.clone()));

        let mut algo = DL85Builder::default()
            .max_depth(2)
            .min_support(50)
            .max_time(10.0)
            .specialization(OptimalDepth2Policy::Enabled)
            .cache(Box::<Trie>::default())
            .heuristic(Box::<NoHeuristic>::default())
            .depth2_search(depth2)
            .error_function(error_fn)
            .build()?;
        algo.fit(&mut cover)?;

        println!("Search statistics: {:#?}", algo.statistics);
        println!("Execution time: {:.3}s", algo.time_rule.elapsed_seconds());

        println!("{}", algo.tree);

        Ok(())
    }
}
