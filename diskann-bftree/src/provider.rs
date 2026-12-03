/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    fmt::Debug,
    future::Future,
    io::{Read, Write},
    num::NonZeroUsize,
    str::FromStr,
};

use diskann_quantization::{
    alloc::{GlobalAllocator, Poly},
    spherical::iface::{self as spherical_iface, try_deserialize, Opaque, Quantizer},
};
use serde::{Deserialize, Serialize};

use bf_tree::{BfTree, Config};
use diskann::{
    default_post_processor,
    error::{ErrorExt, Infallible, RankedError},
    graph::{
        glue::{
            self, Batch, CopyIds, DefaultPostProcessor, InplaceDeleteStrategy, InsertStrategy,
            MultiInsertStrategy, PruneStrategy, SearchStrategy,
        },
        strategy::{FullPrecision, Quantized},
        workingset::map,
        AdjacencyList, SearchOutputBuffer,
    },
    neighbor::{self, Neighbor},
    provider::{DataProvider, DefaultContext, Delete, ElementStatus, HasId, NoopGuard, SetElement},
    utils::VectorRepr,
    ANNError, ANNResult,
};
use diskann_utils::{
    future::{AsyncFriendly, SendFuture},
    lazy_format,
    views::MatrixView,
};
use diskann_vector::{distance::Metric, DistanceFunction, PreprocessedDistanceFunction};

use super::{
    neighbors::{NeighborAccessor, NeighborProvider},
    quant::QuantVectorProvider,
    vectors::VectorProvider,
    AccessError, BfTreeId, NoStore,
};
use crate::fp_store::{BfTreeFpStore, FpBackendSelection, FpStore, GarnetFpStore};
use crate::locks::StripedLocks;
use diskann_providers::model::graph::provider::async_::distances::UnwrapErr;
use diskann_providers::storage::{LoadWith, SaveWith, StorageReadProvider, StorageWriteProvider};

/////////////////////
// BfTreeProvider //
/////////////////////

/// An Bf-tree based implementation of a [`DataProvider`] built around the idea of having up to
/// two layers of vector stores: a full-precision store and an optional quantized store.
/// This provider uses the identity mapping between external and internal vector IDs.
///
/// # Type Parameters:
///
/// * `T`: The primitive element type of the full-precision vector. This is typically some
///   type like `f32` or `half::f16`.
///
/// * `Q`: The full type of the quant vector store. This is not constrained by a trait and
///   rather relies on implementation for several concrete types, including:
///
///   - [`QuantVectorProvider`]: A Bf-Tree based spherical quantized vector store.
///   - [`NoStore`]: Disable quantization altogether. Note that this disables all
///     methods reached through quantization-based [`glue::SearchAccessor`]s at compile-time.
///
/// # Indexing Strategies
///
/// * [`FullPrecision`]: Only retrieves data from the full-precision portion of the index.
///   No quantized vectors are used. During search, start points are filtered from the
///   final results.
///
/// * [`Quantized`]: Performs all operations (search, pruning, insert) entirely in the
///   quantized space using spherical distance functions. Post-processing copies candidate
///   IDs forward without reranking. Fastest option — full-precision vectors are not
///   touched at query time.
///
/// # Examples
///
/// The following code demonstrates how to instantiate and use the `BfTreeProvider` in
/// a number of different scenarios.
///
/// ## Full-Precision Only - No Deletes
///
/// This example demonstrates how to create a `BfTreeProvider` that only supports
/// full-precision vectors.
/// ```
/// use diskann_bftree::provider::{
///     BfTreeProvider, BfTreeProviderParameters
/// };
/// use diskann_bftree::NoStore;
/// use diskann_vector::distance::Metric;
/// use diskann_utils::views::{Init, Matrix};
/// use bf_tree::Config;
/// use std::num::NonZeroUsize;
///
/// let parameters = BfTreeProviderParameters {
///     fp_backend: Default::default(),
///     max_points: 5,
///     num_start_points: NonZeroUsize::new(1).unwrap(),
///     dim: 4,
///     metric: Metric::L2,
///     max_degree: 32,
///     vector_provider_config: Config::default(),
///     quant_vector_provider_config: Config::default(),
///     neighbor_list_provider_config: Config::default(),
///     graph_params: None,
///     use_snapshot: false,
/// };
///
/// // Create a table that supports 5 points and 1 start point.
/// let start_points = Matrix::new(Init(|| 0.0f32), 1, 4);
/// let provider = BfTreeProvider::<f32, _>::new(
///     parameters,
///     start_points.as_view(),
///     NoStore,
/// );
/// ```
///
/// ## Full-Precision and Spherical Quantization
///
/// To create a two-level provider with a spherical quantization-based quant vector store,
/// a `Poly<dyn Quantizer>` can be supplied for the `quant_precursor` argument, as this
/// implements the [`CreateQuantProvider`] trait.
/// ```
/// use diskann_quantization::{
///     alloc::{GlobalAllocator, Poly, poly},
///     algorithms::TransformKind,
///     spherical::{iface, SphericalQuantizer, SupportedMetric, PreScale},
/// };
/// use diskann_utils::views::{Init, Matrix};
/// use diskann_bftree::provider::{
///     BfTreeProvider, BfTreeProviderParameters
/// };
/// use diskann_vector::distance::Metric;
/// use bf_tree::Config;
/// use std::num::NonZeroUsize;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let dim = 4;
/// let data = Matrix::new(Init(|| 1.0f32), 4, dim);
/// let mut rng = StdRng::seed_from_u64(42);
/// let sq = SphericalQuantizer::train(
///     data.as_view(), TransformKind::Null,
///     SupportedMetric::SquaredL2, PreScale::None,
///     &mut rng, GlobalAllocator,
/// ).unwrap();
/// let imp = iface::Impl::<1>::new(sq).unwrap();
/// let poly = Poly::new(imp, GlobalAllocator).unwrap();
/// let quantizer: Poly<dyn iface::Quantizer> = poly!(iface::Quantizer, poly);
///
/// let parameters = BfTreeProviderParameters {
///     fp_backend: Default::default(),
///     max_points: 5,
///     num_start_points: NonZeroUsize::new(1).unwrap(),
///     dim: 4,
///     metric: Metric::L2,
///     max_degree: 32,
///     vector_provider_config: Config::default(),
///     quant_vector_provider_config: Config::default(),
///     neighbor_list_provider_config: Config::default(),
///     graph_params: None,
///     use_snapshot: false,
/// };
///
/// // Create a table that supports 5 points and 1 start point.
/// let start_points = Matrix::new(Init(|| 0.0f32), 1, 4);
/// let provider = BfTreeProvider::<f32, _>::new(
///     parameters,
///     start_points.as_view(),
///     quantizer,
/// );
/// ```
pub struct BfTreeProvider<T, Q = QuantVectorProvider, I = u32>
where
    T: VectorRepr,
    I: BfTreeId,
{
    // The quant vector store. If `Q == NoStore`, the quantized operations are disabled.
    //
    pub(super) quant_vectors: Q,

    // The full vector store.
    //
    pub(super) full_vectors: FpStore<T>,

    // Provider that holds the graph structure as neighbors of vectors.
    //
    pub(crate) neighbor_provider: NeighborProvider<I>,

    // The metric to use for distances
    //
    pub(super) metric: Metric,

    // Graph configuration parameters for persistence
    //
    pub(crate) graph_params: Option<GraphParams>,

    // Whether CPR snapshot support is enabled for this provider's trees.
    pub(crate) use_snapshot: bool,
    // Striped locks for per-vertex synchronization across all stores.
    //
    // # Locking protocol
    //
    // Each mutating operation (`set_element`, `delete`, `write_neighbors`,
    // `set_neighbors`, `append_vector`) acquires exactly **one** stripe lock
    // for the target vertex ID, performs its work, and drops the guard at
    // scope exit. No operation acquires a second lock while holding the first,
    // so **deadlock is structurally impossible** — there is no ordering
    // concern.
    //
    // Reads (`get_neighbors`, `get_vector`) do **not** acquire the stripe
    // lock. They rely on bf-tree's internal thread safety for reads. A reader
    // may therefore observe a partially-updated neighbor list (e.g.,
    // mid-append), but bf-tree guarantees the read will not crash or return
    // corrupt memory. The DiskANN search algorithm tolerates stale neighbor
    // reads — it is approximate by design, and momentary inconsistency
    // affects quality briefly rather than correctness.
    pub(crate) locks: StripedLocks,
}

#[derive(Debug, Clone)]
pub struct BfTreeProviderParameters {
    // The maximum number of valid points that provider can hold.
    pub max_points: usize,

    // The number of start points (frozen points) for graph search entry.
    pub num_start_points: NonZeroUsize,

    // The dimension of the full-precision vectors.
    pub dim: usize,

    // The metric to use for distance computations
    pub metric: Metric,

    // The physical maximum degree (maximum neighbor list capacity per vertex).
    // Callers are responsible for applying any slack factor externally before
    // passing this value.
    pub max_degree: u32,

    // bf-tree config for vector provider.
    // bf-tree requires a minimum circular buffer size relative to leaf_page_size:
    //   - Cache-only mode: cb_size_byte >= 4 * leaf_page_size
    //   - Non cache-only mode: cb_size_byte >= 2 * leaf_page_size
    // The default leaf_page_size is 4096 and default cb_size_byte is 32MB.
    pub vector_provider_config: Config,

    // bf-tree config for quant vector provider.
    // Same minimum circular buffer constraint as above.
    pub quant_vector_provider_config: Config,

    // bf-tree config for neighbor list provider.
    // Same minimum circular buffer constraint as above.
    pub neighbor_list_provider_config: Config,

    // Optional graph configuration parameters for persistence
    pub graph_params: Option<GraphParams>,

    // Whether to enable CPR snapshot support on the underlying bf-trees.
    pub use_snapshot: bool,

    // Which backend stores the full-precision vectors. Default: bf-tree (byte-identical to the
    // pre-fork behavior). `Garnet(...)` stores FP in a standalone Garnet KV over RESP and bf-tree
    // stores no FP; only meaningful for quantized indices. Save/snapshot with the garnet backend
    // is not yet supported (Phase 4 adds backend-aware save/load).
    pub fp_backend: FpBackendSelection,
}

impl<T, Q, I> BfTreeProvider<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Construct a new data provider from empty. Callers of this are required to manually set start
    /// points before performing search tasks.
    ///
    /// This constructor for `BfTreeProvider` should be used when building and constructing from
    /// scratch.
    ///
    /// # Arguments
    /// * `params`: An instance of [`BfTreeProviderParameters`] collecting shared
    ///   configuration information.
    /// * `quant_precursor`: A precursor type for the quantizer layer.
    ///
    /// # Type Constraints
    /// * `Self: StartPoint<T>` - The provider must implement the `StartPoint` trait.
    fn new_empty<TQ>(mut params: BfTreeProviderParameters, quant_precursor: TQ) -> ANNResult<Self>
    where
        Self: StartPoint<T>,
        TQ: CreateQuantProvider<Target = Q>,
    {
        // Force all configs to match the provider-level use_snapshot setting so the
        // underlying bf-trees are always consistent with our snapshot guard.
        params
            .vector_provider_config
            .use_snapshot(params.use_snapshot);
        params
            .neighbor_list_provider_config
            .use_snapshot(params.use_snapshot);
        params
            .quant_vector_provider_config
            .use_snapshot(params.use_snapshot);

        let id_capacity = params
            .max_points
            .checked_add(params.num_start_points.get())
            .ok_or_else(|| {
                ANNError::message("max_points + num_start_points overflows usize".to_string())
            })?;
        crate::id::validate_id_capacity::<I>(id_capacity)?;

        Ok(Self {
            quant_vectors: quant_precursor.create(params.quant_vector_provider_config)?,
            full_vectors: match params.fp_backend.clone() {
                FpBackendSelection::BfTree => {
                    FpStore::BfTree(BfTreeFpStore::new(VectorProvider::new_with_config(
                        params.max_points,
                        params.dim,
                        params.num_start_points.get(),
                        params.vector_provider_config,
                    )?))
                }
                FpBackendSelection::Garnet(garnet_cfg) => {
                    FpStore::Garnet(GarnetFpStore::connect(
                        &garnet_cfg,
                        params.dim,
                        params.max_points,
                        params.num_start_points.get(),
                    )?)
                }
            },
            neighbor_provider: NeighborProvider::new_with_config(
                params.max_degree,
                params.neighbor_list_provider_config,
            )?,
            metric: params.metric,
            graph_params: params.graph_params,
            use_snapshot: params.use_snapshot,
            locks: StripedLocks::new(),
        })
    }

    /// Construct a new data provider with start points initialized.
    ///
    /// This is the primary constructor for `BfTreeProvider` where start points are known from the
    /// beginning. It creates the provider and sets the start points in one operation.
    ///
    /// # Arguments
    /// * `params`: An instance of [`BfTreeProviderParameters`] collecting shared
    ///   configuration information.
    /// * `start_points`: A matrix view containing the start point vectors. The number
    ///   of rows must match `params.num_start_points.get()`.
    /// * `quant_precursor`: A precursor type for the quantizer layer.
    ///
    /// # Type Constraints
    /// * `Self: StartPoint<T>` - The provider must implement the `StartPoint` trait.
    pub fn new<TQ>(
        params: BfTreeProviderParameters,
        start_points: MatrixView<'_, T>,
        quant_precursor: TQ,
    ) -> ANNResult<Self>
    where
        Self: StartPoint<T>,
        TQ: CreateQuantProvider<Target = Q>,
    {
        // Early validation before allocating resources
        if start_points.nrows() != params.num_start_points.get() {
            return Err(ANNError::message(format!(
                "start_points matrix has {} rows, but params.num_start_points is {}",
                start_points.nrows(),
                params.num_start_points.get(),
            )));
        }

        let provider = Self::new_empty(params.clone(), quant_precursor)?;
        provider.set_start_points(Hidden(()), start_points)?;
        // Neighbor lists are created lazily on first write. `get_neighbors`
        // treats a bf-tree `NotFound` as an empty adjacency list, so there is no
        // need to eagerly initialize an empty list for every id up front. This
        // keeps construction O(num_start_points) instead of O(max_points),
        // which matters for billion-scale, larger-than-memory datasets.
        Ok(provider)
    }

    // /// Return a predicate that can be applied to `Iter::filter` to remove start points
    // /// from an iterator of neighbors.
    // ///
    // /// This is used during post-processing
    // ///
    // pub(crate) fn is_not_start_point(&self) -> impl Fn(&Neighbor<u32>) -> bool {
    //     let range = self.full_vectors.start_point_range();
    //     move |neighbor| !range.contains(&neighbor.id.as_index())
    // }

    /// Return a vector of starting points.
    pub fn starting_points(&self) -> ANNResult<Vec<I>> {
        self.full_vectors.starting_points()
    }

    /// An iterator over all ids including start points (even if they are deleted).
    pub fn iter(&self) -> crate::id::IdRange<I> {
        I::id_range(self.full_vectors.total())
    }

    pub fn num_start_points(&self) -> usize {
        self.full_vectors.num_start_points()
    }

    /// Return the maximum number of points (excluding frozen/start points)
    pub fn max_points(&self) -> usize {
        self.full_vectors.max_vectors()
    }

    /// Return the vector dimension
    pub fn dim(&self) -> usize {
        self.full_vectors.dim()
    }

    /// Return the distance metric
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Return the maximum degree from the neighbor provider
    pub fn max_degree(&self) -> u32 {
        self.neighbor_provider.max_degree()
    }
}

impl<T, I> BfTreeProvider<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Return the number of vector reads for full-precision and quant-vectors respectively
    ///
    pub fn counts_for_get_vector(&self) -> (usize, usize) {
        (
            self.full_vectors.num_get_calls(),
            self.quant_vectors.num_get_calls.get(),
        )
    }

    /// Serve quantized-code reads from a slot-indexed in-memory array instead of the bf-tree
    /// quant store (which stays the store of record: snapshots and recovery are unchanged).
    ///
    /// Call after [`BfTreeProvider::new`] or a load, before wrapping the provider in an index;
    /// it fills the array from the quant bf-tree for every slot (`max_points` + start points).
    /// Costs about `slots × code bytes` of memory (e.g. ~4 GB for 10M slots of 392-byte codes).
    pub fn enable_quant_cache(&mut self) -> ANNResult<()> {
        let capacity = self.full_vectors.total();
        self.quant_vectors.enable_cache(capacity)
    }

    /// Whether quantized-code reads are served from the in-memory array.
    pub fn quant_cache_enabled(&self) -> bool {
        self.quant_vectors.cache_enabled()
    }

    /// Bytes reserved by the quantized-code array (0 when disabled).
    pub fn quant_cache_bytes(&self) -> usize {
        self.quant_vectors.cache_bytes()
    }
}

impl<T, I> BfTreeProvider<T, NoStore, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Return the number of vector reads for full-precision and quant-vectors respectively
    ///
    pub fn counts_for_get_vector(&self) -> (usize, usize) {
        (self.full_vectors.num_get_calls(), 0)
    }
}

/// Trait for types that may need cleanup during hard-delete, and that can answer liveness.
///
/// `QuantVectorProvider` implements this to delete its quantized embedding and to report whether
/// one is present. `NoStore` implements deletion as a no-op and has no liveness to report.
pub(crate) trait DeleteQuant {
    fn delete_vector(&self, id: usize);

    /// Liveness of `id` according to the quantized store: `Some(Ok(true))` present,
    /// `Some(Ok(false))` absent/deleted, `Some(Err(_))` unreadable. `None` when there is no
    /// quantized store, in which case the caller falls back to the full-precision store.
    fn is_present(&self, id: usize) -> Option<ANNResult<bool>>;
}

impl DeleteQuant for QuantVectorProvider {
    fn delete_vector(&self, id: usize) {
        QuantVectorProvider::delete_vector(self, id);
    }

    fn is_present(&self, id: usize) -> Option<ANNResult<bool>> {
        if let Some(live) = self.cached_liveness(id) {
            return Some(Ok(live));
        }
        let mut buf = vec![0u8; self.quantizer.bytes()];
        Some(match self.get_vector_into(id, &mut buf) {
            Ok(()) => Ok(true),
            Err(RankedError::Transient(_)) => Ok(false),
            Err(RankedError::Error(e)) => Err(e),
        })
    }
}

impl DeleteQuant for NoStore {
    fn delete_vector(&self, _id: usize) {}

    fn is_present(&self, _id: usize) -> Option<ANNResult<bool>> {
        None
    }
}

/// Hard-delete implementation for `BfTreeProvider`.
///
/// This provider performs **hard deletes**: vector data is immediately and irrecoverably erased
/// from the underlying bf-tree storage when [`Delete::delete`] is called. When a quantized
/// store is present, both the full-precision and quantized entries are removed.
///
/// This has an important consequence for inplace delete: the
/// [`diskann::graph::InplaceDeleteMethod::VisitedAndTopK`] strategy is **incompatible** with this provider
/// because it requires reading the deleted vector's data (via
/// [`InplaceDeleteStrategy::get_delete_element`]) *after* the delete has already been committed.
/// Use [`diskann::graph::InplaceDeleteMethod::OneHop`] or
/// [`diskann::graph::InplaceDeleteMethod::TwoHopAndOneHop`] instead, as these strategies
/// only require neighbor topology (which remains accessible).
impl<T, Q, I> Delete for BfTreeProvider<T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly + DeleteQuant,
    I: BfTreeId,
{
    fn release(
        &self,
        _context: &Self::Context,
        _id: Self::InternalId,
    ) -> impl std::future::Future<Output = Result<(), Self::Error>> + Send {
        std::future::ready(Ok(()))
    }

    fn delete(
        &self,
        _context: &Self::Context,
        gid: &Self::ExternalId,
    ) -> impl std::future::Future<Output = Result<(), Self::Error>> + Send {
        let id = *gid;
        let _guard = self.locks.lock(id.as_index());
        // Only delete vector data here. Neighbor adjacency cleanup (zeroing the
        // deleted vertex's edge list and patching neighbors-of-neighbors) is
        // handled by `DiskANNIndex::inplace_delete` → `drop_adj_list`.
        // Quantized code first: for a quantized index it is the liveness record (see
        // `status_by_internal_id`), so the vertex reads as deleted — and stops being scored by
        // traversal — at the earliest point. The FP vector (possibly in a remote store) follows.
        self.quant_vectors.delete_vector(id.as_index());
        self.full_vectors.delete_vector(id.as_index());

        std::future::ready(Ok(()))
    }

    fn status_by_external_id(
        &self,
        context: &Self::Context,
        gid: &Self::ExternalId,
    ) -> impl std::future::Future<Output = Result<diskann::provider::ElementStatus, Self::Error>> + Send
    {
        self.status_by_internal_id(context, *gid)
    }

    /// Liveness of a vertex.
    ///
    /// For a **quantized** index this is answered by the quantized store, not the full-precision
    /// store. The quantized store lives in the same bf-tree as the graph, is snapshotted and
    /// replayed together with it, and is always local — whereas the FP store may be remote
    /// (Garnet) and outside the snapshot. Consequences:
    /// - no network round trip per check (`inplace_delete` checks every neighbour of the deleted
    ///   vertex: ~one check per edge);
    /// - liveness cannot drift from the graph (Garnet outage, a failed DEL leaving a stale key, a
    ///   Garnet behind the snapshot after restart);
    /// - with replicas that each own a graph+quant copy but share one FP store, each replica's
    ///   answer reflects its own WAL position, keeping replica state deterministic.
    ///
    /// Correctness: `set_element` writes the quantized code before any edge can point to the new
    /// vertex, and `delete` removes the quantized code first, so "quant code present" ⇔ "live".
    /// A full-precision-only index (no quantized store) falls back to the FP store, as before.
    fn status_by_internal_id(
        &self,
        _context: &Self::Context,
        id: Self::InternalId,
    ) -> impl std::future::Future<Output = Result<diskann::provider::ElementStatus, Self::Error>> + Send
    {
        let status = match self.quant_vectors.is_present(id.as_index()) {
            Some(Ok(true)) => Ok(ElementStatus::Valid),
            Some(Ok(false)) => Ok(ElementStatus::Deleted),
            Some(Err(e)) => Err(e),
            None => match self.full_vectors.get_vector_sync(id.as_index()) {
                Ok(_) => Ok(ElementStatus::Valid),
                Err(RankedError::Transient(_)) => Ok(ElementStatus::Deleted),
                Err(RankedError::Error(e)) => Err(e),
            },
        };
        std::future::ready(status)
    }
}

/// Allow `&BfTreeProvider` to implement `IntoIter`
///
impl<T, Q, I> IntoIterator for &BfTreeProvider<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Item = I;
    type IntoIter = crate::id::IdRange<I>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A helper trait to select the quant vector store.
///
/// This is also implemented for [`NoStore`], which explicitly disables deletion
/// related functionality
///
pub trait CreateQuantProvider {
    // The type of the created quant provider.
    //
    type Target;

    // Create a quant provider capable of tracking `max_points` with and additional
    // `frozen_points` at the end.
    //
    fn create(self, bf_tree_config: Config) -> ANNResult<Self::Target>;
}

impl CreateQuantProvider for NoStore {
    type Target = NoStore;
    fn create(self, _bf_tree_config: Config) -> ANNResult<Self::Target> {
        Ok(self)
    }
}

/// Allow a `FixedChunkPQTable` to be promoted to full quant vector store.
///
impl CreateQuantProvider for Poly<dyn Quantizer> {
    type Target = QuantVectorProvider;
    fn create(self, bf_tree_config: Config) -> ANNResult<Self::Target> {
        QuantVectorProvider::new_with_config(self, bf_tree_config)
    }
}

impl<T, Q, I> BfTreeProvider<T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    pub fn neighbors(&self) -> &NeighborProvider<I> {
        &self.neighbor_provider
    }
}

///////////////////
// Data Provider //
///////////////////

impl<T, Q, I> DataProvider for BfTreeProvider<T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type Context = DefaultContext;

    // The `BfTreeProvider` uses the identity map for IDs.
    //
    type InternalId = I;

    // The `BfTreeProvider` uses the identity map for IDs.
    //
    type ExternalId = I;

    // Use a general error type for now.
    //
    type Error = ANNError;

    // No insert-ID recovery.
    type Guard = NoopGuard<I>;

    // Translate an external id to its corresponding internal id.
    //
    fn to_internal_id(
        &self,
        _context: &DefaultContext,
        gid: &Self::ExternalId,
    ) -> Result<Self::InternalId, Self::Error> {
        Ok(*gid)
    }

    // Translate an internal id its corresponding external id.
    //
    fn to_external_id(
        &self,
        _context: &DefaultContext,
        id: Self::InternalId,
    ) -> Result<Self::ExternalId, Self::Error> {
        Ok(id)
    }
}

impl<T, Q, I> HasId for BfTreeProvider<T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type Id = I;
}

////////////////
// SetElement //
////////////////

/// Assign to both the full-precision and quant vector stores
///
impl<T, I> SetElement<&[T]> for BfTreeProvider<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type SetError = ANNError;

    /// Store the provided element in both the full-precision and quant vector stores.
    ///
    /// Full-precision is written first as the authoritative store. This ensures that
    /// if the quant write fails, the worst case is a vector reachable in full-precision
    /// but not yet in quantized search (benign), rather than a quantized ghost with no
    /// full-precision backing data.
    fn set_element(
        &self,
        _context: &Self::Context,
        id: &I,
        element: &[T],
    ) -> impl Future<Output = Result<Self::Guard, Self::SetError>> + Send {
        let _guard = self.locks.lock(id.as_index());

        // First, write to the authoritative full-precision store.
        if let Err(err) = self.full_vectors.set_vector_sync(id.as_index(), element) {
            return std::future::ready(Err(err));
        }

        // Then, write the compressed representation to the quant store.
        if let Err(err) = self.quant_vectors.set_vector_sync(id.as_index(), element) {
            debug_assert!(
                false,
                "quant write failed after full-precision success: {err}"
            );
            return std::future::ready(Err(err));
        }

        std::future::ready(Ok(NoopGuard::new(*id)))
    }
}

/// Assign to just the full-precision store
///
impl<T, I> SetElement<&[T]> for BfTreeProvider<T, NoStore, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type SetError = ANNError;

    /// Store the provided element in just the full-precision vector stores
    ///
    fn set_element(
        &self,
        _context: &Self::Context,
        id: &I,
        element: &[T],
    ) -> impl Future<Output = Result<Self::Guard, Self::SetError>> + Send {
        let _guard = self.locks.lock(id.as_index());

        if let Err(err) = self.full_vectors.set_vector_sync(id.as_index(), element) {
            return std::future::ready(Err(err));
        }

        std::future::ready(Ok(NoopGuard::new(*id)))
    }
}

//////////////////////
// StartPoint Trait //
//////////////////////

/// A struct with a private member that cannot be constructed outside of this module.
///
/// This is used to prevent users from calling internal methods directly.
pub struct Hidden(());

/// A trait for setting the start points of a BfTreeProvider.
///
/// This trait is implemented by `BfTreeProvider` variants that support setting start points.
/// The `Hidden` parameter ensures that users cannot call `set_start_points` directly;
/// they must go through the `BfTreeProvider::new` constructor which handles this internally.
pub trait StartPoint<T> {
    /// Set the start points of the provider.
    ///
    /// # Safety
    /// This method is internal and should not be called directly by users.
    /// Use `BfTreeProvider::new` instead.
    #[doc(hidden)]
    fn set_start_points(&self, hidden: Hidden, start_points: MatrixView<'_, T>) -> ANNResult<()>;
}

////////////////////
// SetStartPoints //
////////////////////

/// Set start points for the BfTreeProvider with quantization.
///
/// This implementation sets both the full-precision and quantized vectors for each
/// start point, as well as initializing empty neighbor lists.
impl<T, I> StartPoint<T> for BfTreeProvider<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    fn set_start_points(&self, _hidden: Hidden, start_points: MatrixView<'_, T>) -> ANNResult<()> {
        let start_point_ids: Vec<I> = self.full_vectors.starting_points()?;
        if start_points.nrows() != start_point_ids.len() {
            return Err(ANNError::message(format!(
                "expected start_points to contain `{}` rows, instead it has {}",
                start_point_ids.len(),
                start_points.nrows(),
            )));
        }

        let mut scratch = self.neighbor_provider.scratch(&self.locks);
        for (id, v) in std::iter::zip(start_point_ids, start_points.row_iter()) {
            // Set the full-precision vector
            self.full_vectors.set_vector_sync(id.as_index(), v)?;
            self.quant_vectors.set_vector_sync(id.as_index(), v)?;
            // Initialize empty neighbor list
            scratch.write_neighbors(id, &[])?;
        }

        Ok(())
    }
}

/// Set start points for the BfTreeProvider without quantization.
///
/// This implementation sets the full-precision vectors for each start point
/// and initializes empty neighbor lists.
impl<T, I> StartPoint<T> for BfTreeProvider<T, NoStore, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    fn set_start_points(&self, _hidden: Hidden, start_points: MatrixView<'_, T>) -> ANNResult<()> {
        let start_point_ids: Vec<I> = self.full_vectors.starting_points()?;
        if start_points.nrows() != start_point_ids.len() {
            return Err(ANNError::message(format!(
                "expected start_points to contain `{}` rows, instead it has {}",
                start_point_ids.len(),
                start_points.nrows(),
            )));
        }

        let mut scratch = self.neighbor_provider.scratch(&self.locks);
        for (id, v) in std::iter::zip(start_point_ids, start_points.row_iter()) {
            // Set the full-precision vector
            self.full_vectors.set_vector_sync(id.as_index(), v)?;
            // Initialize empty neighbor list
            scratch.write_neighbors(id, &[])?;
        }

        Ok(())
    }
}

//////////////////
// FullAccessor //
//////////////////

/// An accessor for retrieving full-precision vectors from the `BfTreeProvider`.
///
/// This type implements [`glue::SearchAccessor`] for the [`BfTreeProvider`].
pub struct FullAccessor<'a, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    /// The host provider.
    provider: &'a BfTreeProvider<T, Q, I>,
    /// The fused query-distance computer.
    computer: T::QueryDistance,
    /// A buffer to store retrieved elements.
    element: Box<[T]>,
}

impl<'a, T, Q, I> FullAccessor<'a, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    pub(crate) fn new(provider: &'a BfTreeProvider<T, Q, I>, query: &[T]) -> Self {
        Self {
            provider,
            computer: T::query_distance(query, provider.metric),
            element: (0..provider.full_vectors.dim())
                .map(|_| T::default())
                .collect(),
        }
    }

    fn get_distance(&mut self, id: I) -> Result<f32, AccessError> {
        self.provider
            .full_vectors
            .get_vector_into(id.as_index(), &mut self.element)
            .map(|_: ()| self.computer.evaluate_similarity(&self.element))
    }
}

impl<T, Q, I> HasId for FullAccessor<'_, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type Id = I;
}

impl<T, Q, I> glue::SearchAccessor for FullAccessor<'_, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    fn starting_points(&self) -> impl Future<Output = ANNResult<Vec<I>>> {
        std::future::ready(self.provider.starting_points())
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        for i in self.provider.starting_points()? {
            f(
                i,
                self.get_distance(i)
                    .escalate("starting point retrieval must succeed")?,
            )
        }
        Ok(())
    }

    async fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        mut pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        let mut neighbors = AdjacencyList::new();
        for n in ids {
            self.provider.neighbors().get_neighbors(n, &mut neighbors)?;
            for &id in neighbors.iter().filter(|i| pred.eval_mut(i)) {
                if let Some(distance) = self
                    .get_distance(id)
                    .allow_transient("skipping deleted vectors")?
                {
                    on_neighbors(id, distance)
                }
            }
        }
        Ok(())
    }
}

///////////////////
// QuantAccessor //
///////////////////

/// How many neighbors ahead to prefetch from the in-memory quant cache during a hop (the default
/// of DiskANN's in-memory stores).
const QUANT_PREFETCH_LOOKAHEAD: usize = 8;

/// An accessor that retrieves the quantized portion of the [`BfTreeProvider`].
///
/// This type implements [`glue::SearchAccessor`] for the [`BfTreeProvider`].
pub struct QuantAccessor<'a, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    provider: &'a BfTreeProvider<T, QuantVectorProvider, I>,
    /// The fused query-distance computer.
    computer: super::quant::QuantQueryComputer,
    /// A buffer to store retrieved elements.
    element: Box<[u8]>,
}

impl<'a, T, I> QuantAccessor<'a, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    pub(crate) fn new(
        provider: &'a BfTreeProvider<T, QuantVectorProvider, I>,
        query: &[T],
    ) -> ANNResult<Self> {
        let computer = provider.quant_vectors.query_computer(query)?;
        Ok(Self {
            provider,
            computer,
            element: (0..provider.quant_vectors.quantizer.bytes())
                .map(|_| u8::default())
                .collect(),
        })
    }

    fn get_distance(&mut self, id: I) -> Result<f32, AccessError> {
        match self
            .provider
            .quant_vectors
            .get_vector_into(id.as_index(), &mut self.element)
        {
            Ok(()) => self
                .computer
                .evaluate(&self.element)
                .map_err(RankedError::Error),
            Err(err) => Err(err),
        }
    }
}

impl<T, I> HasId for QuantAccessor<'_, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Id = I;
}

impl<T, I> glue::SearchAccessor for QuantAccessor<'_, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    fn starting_points(&self) -> impl Future<Output = ANNResult<Vec<I>>> {
        std::future::ready(self.provider.starting_points())
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        for i in self.provider.starting_points()? {
            f(
                i,
                self.get_distance(i)
                    .escalate("starting point retrieval must succeed")?,
            )
        }
        Ok(())
    }

    async fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        mut pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        let mut neighbors = AdjacencyList::new();
        let quant = &self.provider.quant_vectors;
        let lookahead = if quant.cache_enabled() {
            QUANT_PREFETCH_LOOKAHEAD
        } else {
            0
        };
        for n in ids {
            self.provider.neighbors().get_neighbors(n, &mut neighbors)?;
            neighbors.retain(|i| pred.eval_mut(i));
            let len = neighbors.len();

            // With the in-memory quant cache, keep `lookahead` slots in flight so their cache
            // misses overlap (as DiskANN's in-memory stores do); bf-tree reads cannot be
            // prefetched, so without the cache this is skipped.
            for id in neighbors.iter().take(lookahead) {
                quant.prefetch(id.as_index());
            }
            for k in 0..len {
                if lookahead > 0 && k + lookahead < len {
                    quant.prefetch(neighbors[k + lookahead].as_index());
                }
                let id = neighbors[k];
                if let Some(distance) = self
                    .get_distance(id)
                    .allow_transient("skipping deleted vectors")?
                {
                    on_neighbors(id, distance)
                }
            }
        }
        Ok(())
    }
}

///////////////////////
// FullPruneAccessor //
///////////////////////

/// A [`glue::PruneAccessor`] for full-precision vectors in the `BfTreeProvider`.
pub struct FullPruneAccessor<'a, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    provider: &'a BfTreeProvider<T, Q, I>,
    neighbors: NeighborAccessor<'a, I>,
    set: map::Map<I, Box<[T]>, map::Ref<[T]>>,
    distance: T::Distance,
}

impl<'a, T, Q, I> FullPruneAccessor<'a, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    fn new(
        provider: &'a BfTreeProvider<T, Q, I>,
        set: map::Map<I, Box<[T]>, map::Ref<[T]>>,
    ) -> Self {
        Self {
            provider,
            neighbors: provider.neighbor_provider.scratch(&provider.locks),
            set,
            distance: T::distance(provider.metric, Some(provider.full_vectors.dim())),
        }
    }
}

impl<T, Q, I> HasId for FullPruneAccessor<'_, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type Id = I;
}

impl<'q, T, Q, I> glue::PruneAccessor for FullPruneAccessor<'q, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type ElementRef<'a> = &'a [T];

    type View<'a>
        = map::View<'a, I, Box<[T]>, map::Ref<[T]>>
    where
        Self: 'a;

    type Distance<'a>
        = &'a T::Distance
    where
        Self: 'a;

    type Neighbors<'a>
        = diskann::provider::Neighbors<'a, NeighborAccessor<'q, I>>
    where
        Self: 'a;

    fn fill<Itr>(
        &mut self,
        itr: Itr,
    ) -> impl SendFuture<ANNResult<(Self::View<'_>, Self::Distance<'_>)>>
    where
        Itr: ExactSizeIterator<Item = Self::Id> + Clone + Send + Sync,
    {
        let mut buf: Option<Box<[T]>> = None;

        let view = self.set.fill(itr, |i: I| -> ANNResult<_> {
            let mut b = match buf.take() {
                Some(b) => b,
                None => std::iter::repeat_n(T::default(), self.provider.dim()).collect(),
            };

            match self
                .provider
                .full_vectors
                .get_vector_into(i.as_index(), &mut b)
                .allow_transient("transient errors allowed during fill")?
            {
                Some(()) => Ok(Some(b)),
                None => {
                    buf = Some(b);
                    Ok(None)
                }
            }
        });

        let result = view.map(|v| (v, &self.distance));
        std::future::ready(result)
    }

    fn neighbors(&mut self) -> Self::Neighbors<'_> {
        diskann::provider::Neighbors(&mut self.neighbors)
    }
}

////////////////////////
// QuantPruneAccessor //
////////////////////////

/// A [`glue::PruneAccessor`] for quantized vectors in the `BfTreeProvider`.
pub struct QuantPruneAccessor<'a, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    provider: &'a BfTreeProvider<T, QuantVectorProvider, I>,
    neighbors: NeighborAccessor<'a, I>,
    set: map::Map<I, Owned>,
    distance: UnwrapErr<spherical_iface::DistanceComputer, spherical_iface::DistanceError>,
}

impl<'a, T, I> QuantPruneAccessor<'a, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    fn new(
        provider: &'a BfTreeProvider<T, QuantVectorProvider, I>,
        capacity: usize,
    ) -> ANNResult<Self> {
        let distance = provider
            .quant_vectors
            .distance_computer()
            .map(UnwrapErr::new)?;
        let set = map::Builder::new(map::Capacity::Default).build(capacity);
        Ok(Self {
            provider,
            neighbors: provider.neighbor_provider.scratch(&provider.locks),
            set,
            distance,
        })
    }
}

impl<T, I> HasId for QuantPruneAccessor<'_, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Id = I;
}

impl<'q, T, I> glue::PruneAccessor for QuantPruneAccessor<'q, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type ElementRef<'a> = Opaque<'a>;

    type View<'a>
        = map::View<'a, I, Owned>
    where
        Self: 'a;

    type Distance<'a>
        = &'a UnwrapErr<spherical_iface::DistanceComputer, spherical_iface::DistanceError>
    where
        Self: 'a;

    type Neighbors<'a>
        = diskann::provider::Neighbors<'a, NeighborAccessor<'q, I>>
    where
        Self: 'a;

    fn fill<Itr>(
        &mut self,
        itr: Itr,
    ) -> impl SendFuture<ANNResult<(Self::View<'_>, Self::Distance<'_>)>>
    where
        Itr: ExactSizeIterator<Item = Self::Id> + Clone + Send + Sync,
    {
        let mut buf: Option<Box<[u8]>> = None;
        let bytes = self.provider.quant_vectors.quantizer.bytes();

        // Start loading every requested slot before copying them out (no-op without the cache).
        if self.provider.quant_vectors.cache_enabled() {
            for i in itr.clone() {
                self.provider.quant_vectors.prefetch(i.as_index());
            }
        }

        let view = self.set.fill(itr, |i: I| -> ANNResult<_> {
            let mut b = match buf.take() {
                Some(b) => b,
                None => std::iter::repeat_n(0, bytes).collect(),
            };

            match self
                .provider
                .quant_vectors
                .get_vector_into(i.as_index(), &mut b)
                .allow_transient("transient errors allowed during fill")?
            {
                Some(()) => Ok(Some(Owned(b))),
                None => {
                    buf = Some(b);
                    Ok(None)
                }
            }
        });

        let result = view.map(|v| (v, &self.distance));
        std::future::ready(result)
    }

    fn neighbors(&mut self) -> Self::Neighbors<'_> {
        diskann::provider::Neighbors(&mut self.neighbors)
    }
}

/// An owned quantized vector that reborrows to [`Opaque`].
///
/// Unlike inmem providers (which hand back zero-copy references into a contiguous backing
/// array), bf_tree copies vector data out of the tree on every access. The
/// [`diskann::graph::workingset::View`] trait requires `get` to return something that implements
/// `Reborrow<'short, Target = Opaque<'short>>`, so we need an owned type that bridges
/// bf_tree's copy-out model with the working set's reborrow expectation.
pub struct Owned(Box<[u8]>);

impl<'short> diskann_utils::Reborrow<'short> for Owned {
    type Target = Opaque<'short>;
    fn reborrow(&'short self) -> Self::Target {
        Opaque::new(&self.0)
    }
}

////////////////
// Strategies //
////////////////

/// Perform a search entirely in the full-precision space.
///
/// Starting points are not filtered out of the final results.
impl<'a, T, Q, I> SearchStrategy<'a, BfTreeProvider<T, Q, I>, &'a [T]> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type SearchAccessor = FullAccessor<'a, T, Q, I>;
    type SearchAccessorError = Infallible;

    fn search_accessor(
        &'a self,
        provider: &'a BfTreeProvider<T, Q, I>,
        _context: &'a DefaultContext,
        query: &'a [T],
    ) -> Result<Self::SearchAccessor, Self::SearchAccessorError> {
        Ok(FullAccessor::new(provider, query))
    }
}

impl<'a, T, Q, I> DefaultPostProcessor<'a, BfTreeProvider<T, Q, I>, &'a [T]> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    default_post_processor!(glue::Pipeline<glue::FilterStartPoints, CopyIds>);
}

// Pruning
impl<T, Q, I> PruneStrategy<BfTreeProvider<T, Q, I>> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type PruneAccessor<'a> = FullPruneAccessor<'a, T, Q, I>;
    type PruneAccessorError = diskann::error::Infallible;

    fn prune_accessor<'a>(
        &'a self,
        provider: &'a BfTreeProvider<T, Q, I>,
        _context: &'a DefaultContext,
        capacity: usize,
    ) -> Result<Self::PruneAccessor<'a>, Self::PruneAccessorError> {
        let set = map::Builder::new(map::Capacity::Default).build(capacity);
        Ok(FullPruneAccessor::new(provider, set))
    }
}

impl<'a, T, Q, I> InsertStrategy<'a, BfTreeProvider<T, Q, I>, &'a [T]> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type PruneStrategy = Self;
    fn prune_strategy(&self) -> Self::PruneStrategy {
        *self
    }
}

impl<T, Q, B, I> MultiInsertStrategy<BfTreeProvider<T, Q, I>, B> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
    B: for<'a> Batch<Element<'a> = &'a [T]> + Debug,
{
    type Seed = map::Builder<I, map::Ref<[T]>>;
    type FinishError = diskann::error::Infallible;
    type PruneStrategy = Self;
    type InsertStrategy = Self;

    fn insert_strategy(&self) -> Self::InsertStrategy {
        *self
    }

    fn finish<Itr>(
        &self,
        _provider: &BfTreeProvider<T, Q, I>,
        _ctx: &DefaultContext,
        batch: &std::sync::Arc<B>,
        ids: Itr,
    ) -> impl std::future::Future<Output = Result<Self::Seed, Self::FinishError>> + Send
    where
        Itr: ExactSizeIterator<Item = I> + Send,
    {
        let overlay = map::Overlay::from_batch(batch.clone(), ids);
        let builder = map::Builder::new(map::Capacity::Default).with_overlay(overlay);
        std::future::ready(Ok(builder))
    }

    fn seeded_prune_accessor<'a>(
        &'a self,
        provider: &'a BfTreeProvider<T, Q, I>,
        _context: &'a DefaultContext,
        seed: &'a Self::Seed,
        capacity: usize,
    ) -> ANNResult<FullPruneAccessor<'a, T, Q, I>> {
        let set = seed.clone().build(capacity);
        Ok(FullPruneAccessor::new(provider, set))
    }
}

/// Inplace delete strategy using full-precision vectors.
///
/// # Compatibility
///
/// This strategy is used with [`diskann::graph::InplaceDeleteMethod::OneHop`] and
/// [`diskann::graph::InplaceDeleteMethod::TwoHopAndOneHop`]. It is **not compatible** with
/// [`diskann::graph::InplaceDeleteMethod::VisitedAndTopK`] because `BfTreeProvider` performs
/// hard deletes — the vector data is erased before `get_delete_element` is called, causing
/// it to fail.
impl<T, Q, I> InplaceDeleteStrategy<BfTreeProvider<T, Q, I>> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type DeleteElementError = ANNError;
    type DeleteElement<'a> = &'a [T];
    type DeleteElementGuard = Box<[T]>;
    type PruneStrategy = Self;
    type DeleteSearchAccessor<'a> = FullAccessor<'a, T, Q, I>;
    type SearchPostProcessor = CopyIds;
    type SearchStrategy = Self;
    fn search_strategy(&self) -> Self::SearchStrategy {
        Self
    }

    fn prune_strategy(&self) -> Self::PruneStrategy {
        Self
    }

    fn search_post_processor(&self) -> Self::SearchPostProcessor {
        CopyIds
    }

    async fn get_delete_element<'a>(
        &'a self,
        provider: &'a BfTreeProvider<T, Q, I>,
        _context: &'a DefaultContext,
        id: I,
    ) -> Result<Self::DeleteElementGuard, Self::DeleteElementError> {
        use diskann::error::ErrorExt;
        let elt = provider
            .full_vectors
            .get_vector_sync(id.as_index())
            .escalate("get_delete_element: failed to read vector for inplace delete")?
            .into();
        Ok(elt)
    }
}

/// Perform a search entirely in the quantized space.
///
/// Starting points are not filtered out of the final results.
impl<'a, T, I> SearchStrategy<'a, BfTreeProvider<T, QuantVectorProvider, I>, &'a [T]> for Quantized
where
    T: VectorRepr,
    I: BfTreeId,
{
    type SearchAccessor = QuantAccessor<'a, T, I>;
    type SearchAccessorError = ANNError;

    fn search_accessor(
        &'a self,
        provider: &'a BfTreeProvider<T, QuantVectorProvider, I>,
        _context: &'a DefaultContext,
        query: &'a [T],
    ) -> Result<Self::SearchAccessor, Self::SearchAccessorError> {
        QuantAccessor::new(provider, query)
    }
}

impl<'a, T, I> DefaultPostProcessor<'a, BfTreeProvider<T, QuantVectorProvider, I>, &'a [T]>
    for Quantized
where
    T: VectorRepr,
    I: BfTreeId,
{
    default_post_processor!(glue::Pipeline<glue::FilterStartPoints, Rerank>);
}

impl<'a, T, I> InsertStrategy<'a, BfTreeProvider<T, QuantVectorProvider, I>, &'a [T]> for Quantized
where
    T: VectorRepr,
    I: BfTreeId,
{
    type PruneStrategy = Self;
    fn prune_strategy(&self) -> Self::PruneStrategy {
        *self
    }
}

impl<T, B, I> MultiInsertStrategy<BfTreeProvider<T, QuantVectorProvider, I>, B> for Quantized
where
    T: VectorRepr,
    I: BfTreeId,
    B: glue::Batch,
    B: for<'a> Batch<Element<'a> = &'a [T]> + Debug,
{
    type Seed = ();
    type FinishError = diskann::error::Infallible;
    type PruneStrategy = Self;
    type InsertStrategy = Self;

    fn insert_strategy(&self) -> Self::InsertStrategy {
        *self
    }

    fn finish<Itr>(
        &self,
        _provider: &BfTreeProvider<T, QuantVectorProvider, I>,
        _ctx: &DefaultContext,
        _batch: &std::sync::Arc<B>,
        _ids: Itr,
    ) -> impl std::future::Future<Output = Result<Self::Seed, Self::FinishError>> + Send
    where
        Itr: ExactSizeIterator<Item = I> + Send,
    {
        std::future::ready(Ok(()))
    }

    fn seeded_prune_accessor<'a>(
        &'a self,
        provider: &'a BfTreeProvider<T, QuantVectorProvider, I>,
        _context: &'a DefaultContext,
        _seed: &'a (),
        capacity: usize,
    ) -> ANNResult<QuantPruneAccessor<'a, T, I>> {
        QuantPruneAccessor::new(provider, capacity)
    }
}

/// Inplace delete strategy using quantized vectors.
///
/// # Compatibility
///
/// Same constraint as [`FullPrecision`]'s impl: not compatible with
/// [`diskann::graph::InplaceDeleteMethod::VisitedAndTopK`] due to hard deletes.
impl<T, I> InplaceDeleteStrategy<BfTreeProvider<T, QuantVectorProvider, I>> for Quantized
where
    T: VectorRepr,
    I: BfTreeId,
{
    type DeleteElementError = ANNError;
    type DeleteElement<'a> = &'a [T];
    type DeleteElementGuard = Box<[T]>;
    type PruneStrategy = Self;
    type DeleteSearchAccessor<'a> = QuantAccessor<'a, T, I>;
    type SearchPostProcessor = Rerank;
    type SearchStrategy = Self;
    fn search_strategy(&self) -> Self::SearchStrategy {
        *self
    }

    fn prune_strategy(&self) -> Self::PruneStrategy {
        *self
    }

    fn search_post_processor(&self) -> Self::SearchPostProcessor {
        Rerank
    }

    async fn get_delete_element<'a>(
        &'a self,
        provider: &'a BfTreeProvider<T, QuantVectorProvider, I>,
        _context: &'a DefaultContext,
        id: I,
    ) -> Result<Self::DeleteElementGuard, Self::DeleteElementError> {
        use diskann::error::ErrorExt;
        provider
            .full_vectors
            .get_vector_sync(id.as_index())
            .escalate("get_delete_element: failed to read vector for inplace delete")
            .map(Into::into)
    }
}

// Pruning
impl<T, I> PruneStrategy<BfTreeProvider<T, QuantVectorProvider, I>> for Quantized
where
    T: VectorRepr,
    I: BfTreeId,
{
    type PruneAccessor<'a> = QuantPruneAccessor<'a, T, I>;
    type PruneAccessorError = ANNError;

    fn prune_accessor<'a>(
        &'a self,
        provider: &'a BfTreeProvider<T, QuantVectorProvider, I>,
        _context: &'a DefaultContext,
        capacity: usize,
    ) -> Result<Self::PruneAccessor<'a>, Self::PruneAccessorError> {
        QuantPruneAccessor::new(provider, capacity)
    }
}

/// Post-processor that reranks quantized search results using full-precision distances.
#[derive(Debug, Default, Clone, Copy)]
pub struct Rerank;

impl<'a, T, I> glue::SearchPostProcess<QuantAccessor<'a, T, I>, &[T]> for Rerank
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Error = ANNError;

    fn post_process<Itr, B>(
        &self,
        accessor: &mut QuantAccessor<'a, T, I>,
        query: &[T],
        candidates: Itr,
        output: &mut B,
    ) -> impl Future<Output = Result<usize, Self::Error>> + Send
    where
        Itr: Iterator<Item = Neighbor<I>> + Send,
        B: SearchOutputBuffer<I> + Send + ?Sized,
    {
        let provider = accessor.provider;
        let f = T::distance(provider.metric, Some(provider.full_vectors.dim()));

        // Collect candidates so the FP fetch is ONE batched call: a KV backend answers it with a
        // single multi-get round-trip; the bf-tree backend loops internally with semantics identical
        // to the previous per-candidate `get_vector_sync` + `allow_transient` loop (absent/deleted
        // slots are skipped, hard errors abort).
        let cands: Vec<Neighbor<I>> = candidates.collect();
        let slots: Vec<usize> = cands.iter().map(|n| n.id().as_index()).collect();
        let mut fetched: Vec<Option<Vec<T>>> = Vec::new();
        if let Err(e) = provider.full_vectors.get_many(&slots, &mut fetched) {
            if provider.full_vectors.degrade_on_error() {
                // Networked FP backend unavailable (breaker open / transient failure): degrade to
                // quantized-only ordering — pass the candidates through in their incoming order
                // rather than failing the search. Lower recall, still valid results.
                return std::future::ready(Ok(output.extend(cands)));
            }
            return std::future::ready(Err(e));
        }

        let mut reranked = Vec::new();
        for (n, maybe_vec) in cands.iter().zip(fetched.into_iter()) {
            if let Some(vec) = maybe_vec {
                reranked.push(Neighbor::new(*n.id(), f.evaluate_similarity(query, &vec)));
            }
            // None => deleted/missing candidate — skip.
        }

        reranked.sort_unstable_by(neighbor::ord::fast_distance);
        std::future::ready(Ok(output.extend(reranked)))
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct BfTreeParams {
    pub bytes: usize,
    pub max_record_size: usize,
    pub leaf_page_size: usize,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct QuantParams {
    pub params_quant: BfTreeParams,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct SavedParams {
    pub max_points: usize,
    pub frozen_points: NonZeroUsize,
    pub dim: usize,
    pub metric: String,
    pub max_degree: u32,
    pub prefix: String,
    pub params_vector: BfTreeParams,
    pub params_neighbor: BfTreeParams,
    pub quant_params: Option<QuantParams>,
    pub graph_params: Option<GraphParams>,
    /// Whether the original model was in-memory (`true`) or on-disk (`false`).
    pub is_memory: bool,
    /// Whether CPR snapshot support was enabled.
    #[serde(default)]
    pub use_snapshot: bool,
    /// Width in bytes of the vertex id type the index was built with
    /// (`size_of::<I>()`). Defaults to 4 (`u32`) for indexes saved before this
    /// field existed, all of which used `u32` ids.
    #[serde(default = "default_id_width")]
    pub id_width: usize,
    /// Which backend held the full-precision vectors when this snapshot was written. `"bftree"`
    /// (the serde default, so pre-existing snapshots parse unchanged) means `vectors.bftree` is part
    /// of the snapshot; `"garnet"` means FP lives in an external Garnet KV and the snapshot contains
    /// no FP store — load must go through `load_with_backend` with the garnet endpoints.
    #[serde(default = "default_fp_backend")]
    pub fp_backend: String,
    /// Garnet key prefix the FP vectors were written under (garnet mode only; ignored for bftree).
    /// Defaults to `"fp:"` — the only prefix that existed before this field — so earlier garnet
    /// snapshots load unchanged. A garnet load whose configured prefix differs is refused: every
    /// rerank lookup would miss and searches would return empty results instead of failing.
    #[serde(default = "default_fp_key_prefix")]
    pub fp_key_prefix: String,
}

/// Default [`SavedParams::id_width`] for legacy indexes (all of which were `u32`).
fn default_fp_key_prefix() -> String {
    "fp:".to_string()
}

fn default_fp_backend() -> String {
    "bftree".to_string()
}

fn default_id_width() -> usize {
    std::mem::size_of::<u32>()
}

/// Validate, on load, that the persisted id metadata is compatible with the id type
/// `I` the caller is loading as: the width must match what the index was built with,
/// and the capacity must fit in `I`.
fn validate_loaded_id_params<I: BfTreeId>(saved_params: &SavedParams) -> ANNResult<()> {
    let expected = std::mem::size_of::<I>();
    if saved_params.id_width != expected {
        return Err(ANNError::message(format!(
            "index was built with {}-byte vertex ids but is being loaded with a {expected}-byte \
             id type; load it with the matching id type",
            saved_params.id_width,
        )));
    }
    let id_capacity = saved_params
        .max_points
        .checked_add(saved_params.frozen_points.get())
        .ok_or_else(|| {
            ANNError::message("max_points + frozen_points overflows usize".to_string())
        })?;
    crate::id::validate_id_capacity::<I>(id_capacity)
}

/// The element type of the full-precision vectors stored in the index.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum VectorDtype {
    F32,
    F16,
    U8,
    I8,
}

/// A trait for mapping concrete vector element types to their [`VectorDtype`]
/// discriminant at compile time.
pub trait AsVectorDtype {
    const DATA_TYPE: VectorDtype;
}

impl AsVectorDtype for f32 {
    const DATA_TYPE: VectorDtype = VectorDtype::F32;
}

impl AsVectorDtype for half::f16 {
    const DATA_TYPE: VectorDtype = VectorDtype::F16;
}

impl AsVectorDtype for i8 {
    const DATA_TYPE: VectorDtype = VectorDtype::I8;
}

impl AsVectorDtype for u8 {
    const DATA_TYPE: VectorDtype = VectorDtype::U8;
}

/// Graph configuration parameters persisted alongside the index.
/// These are needed to reconstruct the `DiskANNIndex` config on load.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GraphParams {
    /// l_build is the search list size used during index construction.
    /// When inserting a new vector into the DiskANN graph, the algorithm
    /// performs a greedy search to find the best neighbors to connect to.
    /// l_build controls how many candidate nodes are tracked during that search.
    pub l_build: usize,
    /// alpha is the pruning aggressiveness parameter used during graph
    /// construction. During pruning, when deciding whether to keep a candidate
    /// neighbor k for node i, the algorithm checks if there's already a
    /// closer neighbor j that "occludes" k. The occlusion test is is governed by alpha.
    pub alpha: f32,
    /// backedge_ratio controls how many reverse (back) edges are added after
    /// pruning during graph construction.
    pub backedge_ratio: f32,
    /// vector_dtype indicates the data type of the vectors stored in the index, which is necessary for correctly interpreting the raw bytes of the vectors when loading the index from disk.
    pub vector_dtype: VectorDtype,
}

/// Helper struct for generating consistent file paths for BfTreeProvider persistence.
/// Centralizes all path patterns to avoid hardcoded strings throughout the codebase.
pub struct BfTreePaths;

impl BfTreePaths {
    /// Returns the path for the parameters JSON file
    pub fn params_json(prefix: &str) -> String {
        format!("{}_params.json", prefix)
    }

    /// Returns the path for the vectors BfTree file
    pub fn vectors_bftree(prefix: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(format!("{}_vectors.bftree", prefix))
    }

    /// Returns the path for the neighbors BfTree file
    pub fn neighbors_bftree(prefix: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(format!("{}_neighbors.bftree", prefix))
    }

    /// Returns the path for the quantized vectors BfTree file
    pub fn quant_bftree(prefix: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(format!("{}_quant.bftree", prefix))
    }

    /// Returns the path for the delete bitmap file
    pub fn delete_bin(prefix: &str) -> String {
        format!("{}_delete.bin", prefix)
    }

    /// Returns the path for the spherical quantizer data file
    pub fn quant_data_bin(prefix: &str) -> String {
        format!("{}_quant_data.bin", prefix)
    }
}

/// Save a BfTree to disk via CPR snapshot.
///
/// # Errors
///
/// Returns an error if `use_snapshot` is false, indicating the tree was not
/// configured with snapshot support.
fn save_bftree(
    tree: &BfTree,
    target_path: std::path::PathBuf,
    use_snapshot: bool,
) -> ANNResult<()> {
    if !use_snapshot {
        return Err(ANNError::message(
            "cannot snapshot a BfTree that was not configured with use_snapshot(true)",
        ));
    }
    tree.cpr_snapshot(&target_path);
    Ok(())
}

/// A bf-tree to snapshot and the file its snapshot goes to (see `snapshot_metadata`).
pub struct SnapshotTarget<'a> {
    /// The live tree.
    pub tree: &'a BfTree,
    /// Where its snapshot file goes.
    pub path: std::path::PathBuf,
}

/// Load a BfTree from a CPR snapshot file.
///
/// The 0.5.x loader reconstructs config from the snapshot file header, so
/// no external `BfTreeParams` are needed.
fn load_bftree(snapshot_path: std::path::PathBuf, use_snapshot: bool) -> Result<BfTree, ANNError> {
    BfTree::new_from_cpr_snapshot(snapshot_path, use_snapshot, None, None, None)
        .map_err(|e| ANNError::from(super::ConfigError(e)))
}

//////////////////////
// Serialization    //
//////////////////////

impl<T, I> SaveWith<String> for BfTreeProvider<T, NoStore, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Ok = usize;
    type Error = ANNError;

    async fn save_with<P>(&self, storage: &P, prefix: &String) -> Result<Self::Ok, Self::Error>
    where
        P: StorageWriteProvider,
    {
        let targets = self.snapshot_metadata(storage, prefix)?;
        for t in targets {
            save_bftree(t.tree, t.path, self.use_snapshot)?;
        }
        Ok(0)
    }
}

impl<T, I> BfTreeProvider<T, NoStore, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Write the parts of a snapshot that are not bf-trees (`params.json`, and the quantizer when
    /// there is one) under `prefix`, and return the bf-trees to snapshot with the file each one
    /// goes to. [`SaveWith::save_with`] snapshots them one after another; a caller that wants
    /// them taken concurrently, or alongside writes (`BfTree::cpr_snapshot_with_cut` in the bf-tree
    /// fork), snapshots them itself.
    pub fn snapshot_metadata<P>(
        &self,
        storage: &P,
        prefix: &String,
    ) -> Result<Vec<SnapshotTarget<'_>>, ANNError>
    where
        P: StorageWriteProvider,
    {
        if !self.use_snapshot {
            return Err(ANNError::message(
                "cannot snapshot a BfTree that was not configured with use_snapshot(true)",
            ));
        }
        let mut targets = Vec::with_capacity(3);
        if self.full_vectors.is_garnet() {
            return Err(ANNError::message(
                "save/snapshot is not yet supported with the garnet FP backend: the FP store \
                 lives in Garnet and is repopulated from the WAL on recovery (backend-aware \
                 save/load lands in Phase 4)"
                    .to_string(),
            ));
        }
        let saved_params = SavedParams {
            max_points: self.max_points(),
            frozen_points: NonZeroUsize::new(self.num_start_points())
                .ok_or_else(|| ANNError::message("num_start_points is zero"))?,
            dim: self.dim(),
            metric: self.metric().as_str().to_string(),
            max_degree: self.max_degree(),
            prefix: prefix.clone(),
            params_vector: BfTreeParams {
                bytes: self.full_vectors.config().get_cb_size_byte(),
                max_record_size: self.full_vectors.config().get_cb_max_record_size(),
                leaf_page_size: self.full_vectors.config().get_leaf_page_size(),
            },
            params_neighbor: BfTreeParams {
                bytes: self.neighbor_provider.config().get_cb_size_byte(),
                max_record_size: self.neighbor_provider.config().get_cb_max_record_size(),
                leaf_page_size: self.neighbor_provider.config().get_leaf_page_size(),
            },
            quant_params: None,
            graph_params: self.graph_params.clone(),
            is_memory: self.full_vectors.config().is_memory_backend(),
            use_snapshot: self.use_snapshot,
            id_width: std::mem::size_of::<I>(),
            fp_backend: "bftree".to_string(),
            fp_key_prefix: default_fp_key_prefix(),
        };

        debug_assert_eq!(
            self.full_vectors.config().is_memory_backend(),
            self.neighbor_provider.config().is_memory_backend(),
            "Vector and neighbor stores have mismatched storage backends"
        );

        {
            let params_filename = BfTreePaths::params_json(&saved_params.prefix);
            let params_json = serde_json::to_string(&saved_params).map_err(|e| {
                ANNError::message(lazy_format!(move, "Failed to serialize params: {}", e))
            })?;
            let mut params_writer = storage.create_for_write(&params_filename)?;
            params_writer.write_all(params_json.as_bytes())?;
        }

        targets.push(SnapshotTarget {
            tree: self.full_vectors.bftree(),
            path: BfTreePaths::vectors_bftree(&saved_params.prefix),
        });
        targets.push(SnapshotTarget {
            tree: self.neighbor_provider.bftree(),
            path: BfTreePaths::neighbors_bftree(&saved_params.prefix),
        });

        Ok(targets)
    }
}

impl<T, I> LoadWith<String> for BfTreeProvider<T, NoStore, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Error = ANNError;

    async fn load_with<P>(storage: &P, prefix: &String) -> Result<Self, Self::Error>
    where
        P: StorageReadProvider,
    {
        let saved_params: SavedParams = {
            let params_filename = BfTreePaths::params_json(prefix);
            let mut params_reader = storage.open_reader(&params_filename)?;
            let mut params_json = String::new();
            params_reader.read_to_string(&mut params_json)?;
            serde_json::from_str(&params_json).map_err(|e| {
                ANNError::message(lazy_format!(move, "Failed to deserialize params: {}", e))
            })?
        };

        validate_loaded_id_params::<I>(&saved_params)?;

        let metric = Metric::from_str(&saved_params.metric)
            .map_err(|e| ANNError::message(lazy_format!(move, "Failed to parse metric: {}", e)))?;

        let vector_index = load_bftree(
            BfTreePaths::vectors_bftree(&saved_params.prefix),
            saved_params.use_snapshot,
        )?;
        let full_vectors = FpStore::BfTree(BfTreeFpStore::new(
            VectorProvider::<T>::new_from_bftree(
                saved_params.max_points,
                saved_params.dim,
                saved_params.frozen_points.get(),
                vector_index,
            ),
        ));

        let adjacency_list_index = load_bftree(
            BfTreePaths::neighbors_bftree(&saved_params.prefix),
            saved_params.use_snapshot,
        )?;
        let neighbor_provider =
            NeighborProvider::<I>::new_from_bftree(saved_params.max_degree, adjacency_list_index)?;

        Ok(Self {
            quant_vectors: NoStore,
            full_vectors,
            neighbor_provider,
            metric,
            graph_params: saved_params.graph_params,
            use_snapshot: saved_params.use_snapshot,
            locks: StripedLocks::new(),
        })
    }
}

impl<T, I> SaveWith<String> for BfTreeProvider<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Ok = usize;
    type Error = ANNError;

    async fn save_with<P>(&self, storage: &P, prefix: &String) -> Result<Self::Ok, Self::Error>
    where
        P: StorageWriteProvider,
    {
        let targets = self.snapshot_metadata(storage, prefix)?;
        for t in targets {
            save_bftree(t.tree, t.path, self.use_snapshot)?;
        }
        Ok(0)
    }
}

impl<T, I> BfTreeProvider<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Write the parts of a snapshot that are not bf-trees (`params.json`, and the quantizer when
    /// there is one) under `prefix`, and return the bf-trees to snapshot with the file each one
    /// goes to. [`SaveWith::save_with`] snapshots them one after another; a caller that wants
    /// them taken concurrently, or alongside writes (`BfTree::cpr_snapshot_with_cut` in the bf-tree
    /// fork), snapshots them itself.
    pub fn snapshot_metadata<P>(
        &self,
        storage: &P,
        prefix: &String,
    ) -> Result<Vec<SnapshotTarget<'_>>, ANNError>
    where
        P: StorageWriteProvider,
    {
        if !self.use_snapshot {
            return Err(ANNError::message(
                "cannot snapshot a BfTree that was not configured with use_snapshot(true)",
            ));
        }
        let mut targets = Vec::with_capacity(3);
        // In garnet mode the FP store lives in an external Garnet KV: the snapshot contains the
        // neighbor + quant bf-trees and metadata, but NO FP bf-tree (Garnet's data survives
        // restarts on its own; recovery reconnects and replays the WAL tail). The FP params slot in
        // the JSON is filled from the quant config purely to keep the shape-stable format populated
        // — it is never read on a garnet-mode load.
        let is_garnet = self.full_vectors.is_garnet();
        let fp_params = if is_garnet {
            BfTreeParams {
                bytes: self.quant_vectors.config().get_cb_size_byte(),
                max_record_size: self.quant_vectors.config().get_cb_max_record_size(),
                leaf_page_size: self.quant_vectors.config().get_leaf_page_size(),
            }
        } else {
            BfTreeParams {
                bytes: self.full_vectors.config().get_cb_size_byte(),
                max_record_size: self.full_vectors.config().get_cb_max_record_size(),
                leaf_page_size: self.full_vectors.config().get_leaf_page_size(),
            }
        };
        let saved_params = SavedParams {
            max_points: self.max_points(),
            frozen_points: NonZeroUsize::new(self.num_start_points())
                .ok_or_else(|| ANNError::message("num_start_points is zero"))?,
            dim: self.dim(),
            metric: self.metric().as_str().to_string(),
            max_degree: self.max_degree(),
            prefix: prefix.clone(),
            params_vector: fp_params,
            params_neighbor: BfTreeParams {
                bytes: self.neighbor_provider.config().get_cb_size_byte(),
                max_record_size: self.neighbor_provider.config().get_cb_max_record_size(),
                leaf_page_size: self.neighbor_provider.config().get_leaf_page_size(),
            },
            quant_params: Some(QuantParams {
                params_quant: BfTreeParams {
                    bytes: self.quant_vectors.config().get_cb_size_byte(),
                    max_record_size: self.quant_vectors.config().get_cb_max_record_size(),
                    leaf_page_size: self.quant_vectors.config().get_leaf_page_size(),
                },
            }),
            graph_params: self.graph_params.clone(),
            is_memory: if is_garnet {
                self.neighbor_provider.config().is_memory_backend()
            } else {
                self.full_vectors.config().is_memory_backend()
            },
            use_snapshot: self.use_snapshot,
            id_width: std::mem::size_of::<I>(),
            fp_backend: if is_garnet { "garnet" } else { "bftree" }.to_string(),
            fp_key_prefix: self
                .full_vectors
                .key_prefix()
                .map(str::to_string)
                .unwrap_or_else(default_fp_key_prefix),
        };

        debug_assert_eq!(
            self.neighbor_provider.config().is_memory_backend(),
            self.quant_vectors.config().is_memory_backend(),
            "Neighbor and quant stores have mismatched storage backends"
        );
        if !is_garnet {
            debug_assert_eq!(
                self.full_vectors.config().is_memory_backend(),
                self.neighbor_provider.config().is_memory_backend(),
                "Vector and neighbor stores have mismatched storage backends"
            );
        }

        {
            let params_filename = BfTreePaths::params_json(&saved_params.prefix);
            let params_json = serde_json::to_string(&saved_params).map_err(|e| {
                ANNError::message(lazy_format!(move, "Failed to serialize params: {}", e))
            })?;
            let mut params_writer = storage.create_for_write(&params_filename)?;
            params_writer.write_all(params_json.as_bytes())?;
        }

        if !is_garnet {
            targets.push(SnapshotTarget {
                tree: self.full_vectors.bftree(),
                path: BfTreePaths::vectors_bftree(&saved_params.prefix),
            });
        }
        targets.push(SnapshotTarget {
            tree: self.neighbor_provider.bftree(),
            path: BfTreePaths::neighbors_bftree(&saved_params.prefix),
        });
        targets.push(SnapshotTarget {
            tree: self.quant_vectors.bftree(),
            path: BfTreePaths::quant_bftree(&saved_params.prefix),
        });

        let filename = BfTreePaths::quant_data_bin(&saved_params.prefix);
        let serialized = self
            .quant_vectors
            .quantizer
            .serialize(GlobalAllocator)
            .map_err(|e| ANNError::message(lazy_format!(move, "{e}")))?;
        let mut writer = storage.create_for_write(&filename)?;
        writer.write_all(&serialized)?;

        Ok(targets)
    }
}

impl<T, I> BfTreeProvider<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Load a quantized provider with an explicit FP-backend selection.
    ///
    /// This is the load entry point that supports both FP backends. Endpoints are deployment
    /// configuration, not snapshot state, so the caller supplies the selection (typically mapped
    /// from its own config): `BfTree` loads `vectors.bftree` from the snapshot exactly as before;
    /// `Garnet(cfg)` skips it and reconnects to the Garnet server (whose data survived the restart;
    /// the caller's WAL-tail replay re-writes any FP newer than the snapshot, idempotently).
    ///
    /// The snapshot records which backend wrote it; a mismatch with the requested selection is a
    /// hard error, because loading a garnet-written snapshot in bftree mode has no FP bf-tree to
    /// read, and loading a bftree-written snapshot in garnet mode would rerank against a Garnet
    /// store that never received those vectors — a silent recall collapse.
    pub async fn load_with_backend<P>(
        storage: &P,
        prefix: &String,
        fp_backend: FpBackendSelection,
    ) -> Result<Self, ANNError>
    where
        P: StorageReadProvider,
    {
        let saved_params: SavedParams = {
            let params_filename = BfTreePaths::params_json(prefix);
            let mut params_reader = storage.open_reader(&params_filename)?;
            let mut params_json = String::new();
            params_reader.read_to_string(&mut params_json)?;
            serde_json::from_str(&params_json).map_err(|e| {
                ANNError::message(lazy_format!(move, "Failed to deserialize params: {}", e))
            })?
        };

        validate_loaded_id_params::<I>(&saved_params)?;

        let _quant_params = saved_params.quant_params.as_ref().ok_or_else(|| {
            ANNError::message("Missing quant_params in saved params for quantized provider")
        })?;

        // Snapshot backend vs requested backend must agree (see doc comment).
        let requested_garnet = matches!(fp_backend, FpBackendSelection::Garnet(_));
        let saved_garnet = saved_params.fp_backend == "garnet";
        if requested_garnet != saved_garnet {
            return Err(ANNError::message(lazy_format!(
                move,
                "FP backend mismatch: snapshot was written with fp_backend={} but load requested {} \
                 — reload with the matching fp_backend (or rebuild the index under the new backend)",
                saved_params.fp_backend,
                if requested_garnet { "garnet" } else { "bftree" }
            )));
        }

        let metric = Metric::from_str(&saved_params.metric)
            .map_err(|e| ANNError::message(lazy_format!(move, "Failed to parse metric: {}", e)))?;

        let full_vectors = match fp_backend {
            FpBackendSelection::BfTree => {
                let vector_index = load_bftree(
                    BfTreePaths::vectors_bftree(&saved_params.prefix),
                    saved_params.use_snapshot,
                )?;
                FpStore::BfTree(BfTreeFpStore::new(VectorProvider::<T>::new_from_bftree(
                    saved_params.max_points,
                    saved_params.dim,
                    saved_params.frozen_points.get(),
                    vector_index,
                )))
            }
            FpBackendSelection::Garnet(garnet_cfg) => {
                if garnet_cfg.key_prefix != saved_params.fp_key_prefix {
                    return Err(ANNError::message(lazy_format!(
                        move,
                        "FP key prefix mismatch: snapshot's vectors are under key_prefix {:?} but \
                         the config requests {:?} — every rerank lookup would miss; set \
                         fp_garnet.key_prefix to {:?}",
                        saved_params.fp_key_prefix,
                        garnet_cfg.key_prefix,
                        saved_params.fp_key_prefix
                    )));
                }
                FpStore::Garnet(GarnetFpStore::connect(
                    &garnet_cfg,
                    saved_params.dim,
                    saved_params.max_points,
                    saved_params.frozen_points.get(),
                )?)
            }
        };

        let adjacency_list_index = load_bftree(
            BfTreePaths::neighbors_bftree(&saved_params.prefix),
            saved_params.use_snapshot,
        )?;
        let neighbor_provider =
            NeighborProvider::<I>::new_from_bftree(saved_params.max_degree, adjacency_list_index)?;

        let filename = BfTreePaths::quant_data_bin(&saved_params.prefix);
        let mut reader = storage.open_reader(&filename)?;
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        let quantizer: Poly<dyn Quantizer> = try_deserialize(&bytes, GlobalAllocator)
            .map_err(|e| ANNError::message(lazy_format!(move, "{e}")))?;

        let quant_vector_index = load_bftree(
            BfTreePaths::quant_bftree(&saved_params.prefix),
            saved_params.use_snapshot,
        )?;
        let quant_vectors = QuantVectorProvider::new_from_bftree(quantizer, quant_vector_index);

        Ok(Self {
            quant_vectors,
            full_vectors,
            neighbor_provider,
            metric,
            graph_params: saved_params.graph_params,
            use_snapshot: saved_params.use_snapshot,
            locks: StripedLocks::new(),
        })
    }
}

impl<T, I> LoadWith<String> for BfTreeProvider<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Error = ANNError;

    async fn load_with<P>(storage: &P, prefix: &String) -> Result<Self, Self::Error>
    where
        P: StorageReadProvider,
    {
        // The no-argument trait path is the bftree-mode load (endpoints can't travel through it).
        // A garnet-written snapshot fails here with the mismatch error directing callers to
        // `load_with_backend`.
        Self::load_with_backend(storage, prefix, FpBackendSelection::BfTree).await
    }
}

///////////
// Tests //
///////////

/// These unit tests target the correctness and functionality of Bf-Tree data provider
/// For functionality tests, Bf-Tree data provider runs against edge cases and is verified with hard-coded ground truth
/// For correctness tests, Bf-Tree data provider runs common workflows and is verified with the inmem data provider
///
/// Note that the test scenarios here should focus on assumptions made at the data provider level such as 'new vector should
/// have no neighbors'. Tests at individual index provider level should be added in the correponding provider mod instead while
/// tests regarding DiskANN async algorithms should be added to index::diskann_async
///
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::neighbors::NeighborProvider;
    use crate::quant::create_test_quantizer;
    use crate::vectors::VectorProvider;
    use diskann::{
        graph::DiskANNIndex,
        graph::{self, search::Knn},
        neighbor::BackInserter,
    };
    use diskann_providers::storage::FileStorageProvider;
    use diskann_utils::views::{Init, Matrix};

    fn create_quant_index() -> Arc<DiskANNIndex<BfTreeProvider<f32, QuantVectorProvider>>> {
        let start_point = Matrix::new(Init(|| 0.0f32), 1, 5);
        let dim = 5;
        let logical_max_degree = 6;
        let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
        let metric = Metric::L2;

        let provider = BfTreeProvider::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: 20,
                num_start_points: NonZeroUsize::new(1).unwrap(),
                dim,
                metric,
                max_degree: physical_max_degree,
                vector_provider_config: Config::default(),
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: Config::default(),
                graph_params: None,
                use_snapshot: false,
            },
            start_point.as_view(),
            create_test_quantizer(5),
        )
        .unwrap();

        let index_config = graph::config::Builder::new_with(
            logical_max_degree as usize,
            graph::config::MaxDegree::new(physical_max_degree as usize),
            10,
            metric.into(),
            |_| {},
        )
        .build()
        .unwrap();

        Arc::new(DiskANNIndex::new(index_config, provider, None))
    }

    #[tokio::test]
    async fn test_quantized_index_search() {
        let index = create_quant_index();
        let ctx = &DefaultContext;

        for i in 0..15 {
            let point = vec![i as f32; 5];
            index
                .insert(&Quantized, ctx, &i, point.as_slice())
                .await
                .unwrap();
        }

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                params,
                &Quantized,
                &DefaultContext,
                query.as_slice(),
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .await
            .unwrap();

        assert_eq!(
            res.result_count, k as u32,
            "there are 15 points and we're asking for {}, we expect {}",
            5, k
        );
        assert_eq!(*neighbors[0].id(), 3);
    }

    /// Liveness of a quantized index follows the quantized store, not the full-precision store:
    /// a missing FP vector does not make a vertex dead, and a stale FP vector does not make a
    /// deleted vertex alive.
    #[tokio::test]
    async fn test_quantized_status_follows_quant_store() {
        let ctx = &DefaultContext;
        let start_point = Matrix::new(Init(|| 0.0f32), 1, 5);
        let provider: BfTreeProvider<f32, QuantVectorProvider, u32> = BfTreeProvider::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: 10,
                num_start_points: NonZeroUsize::new(1).unwrap(),
                dim: 5,
                metric: Metric::L2,
                max_degree: 8,
                vector_provider_config: Config::default(),
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: Config::default(),
                graph_params: None,
                use_snapshot: false,
            },
            start_point.as_view(),
            create_test_quantizer(5),
        )
        .unwrap();

        for i in 0u32..4 {
            let v: Vec<f32> = (0..5).map(|j| (i * 5 + j) as f32).collect();
            provider.set_element(ctx, &i, &v).await.unwrap();
            assert_eq!(
                provider.status_by_internal_id(ctx, i).await.unwrap(),
                ElementStatus::Valid
            );
        }

        // FP vector missing, quantized code present -> still a live vertex.
        provider.full_vectors.delete_vector(0);
        assert_eq!(
            provider.status_by_internal_id(ctx, 0).await.unwrap(),
            ElementStatus::Valid
        );

        // Quantized code missing, FP vector present (e.g. a stale FP key) -> deleted.
        provider.quant_vectors.delete_vector(1);
        assert_eq!(
            provider.status_by_internal_id(ctx, 1).await.unwrap(),
            ElementStatus::Deleted
        );

        // The bulk path agrees.
        let mut seen: Vec<(u32, ElementStatus)> = Vec::new();
        provider
            .statuses_unordered(ctx, [0u32, 1, 2].into_iter(), |s, id| {
                seen.push((id, s.unwrap()))
            })
            .await
            .unwrap();
        seen.sort_by_key(|(id, _)| *id);
        assert_eq!(
            seen,
            vec![
                (0, ElementStatus::Valid),
                (1, ElementStatus::Deleted),
                (2, ElementStatus::Valid)
            ]
        );

        // A full delete removes both.
        provider.delete(ctx, &2).await.unwrap();
        assert_eq!(
            provider.status_by_internal_id(ctx, 2).await.unwrap(),
            ElementStatus::Deleted
        );
    }

    /// Build and search a quantized index whose vertex ids are `u64` rather than the
    /// default `u32`. This exercises the full generic pipeline end-to-end (set_element,
    /// `u64`-keyed neighbor storage via `bytemuck`, greedy search, and rerank) to prove
    /// that the `BfTreeProvider<_, _, u64>` path is functional and not merely compilable.
    #[tokio::test]
    async fn test_quantized_index_search_u64_ids() {
        let start_point = Matrix::new(Init(|| 0.0f32), 1, 5);
        let dim = 5;
        let logical_max_degree = 6;
        let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
        let metric = Metric::L2;

        let provider: BfTreeProvider<f32, QuantVectorProvider, u64> = BfTreeProvider::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: 20,
                num_start_points: NonZeroUsize::new(1).unwrap(),
                dim,
                metric,
                max_degree: physical_max_degree,
                vector_provider_config: Config::default(),
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: Config::default(),
                graph_params: None,
                use_snapshot: false,
            },
            start_point.as_view(),
            create_test_quantizer(5),
        )
        .unwrap();

        let index_config = graph::config::Builder::new_with(
            logical_max_degree as usize,
            graph::config::MaxDegree::new(physical_max_degree as usize),
            10,
            metric.into(),
            |_| {},
        )
        .build()
        .unwrap();

        let index = Arc::new(DiskANNIndex::new(index_config, provider, None));
        let ctx = &DefaultContext;

        for i in 0u64..15 {
            let point = vec![i as f32; 5];
            index
                .insert(&Quantized, ctx, &i, point.as_slice())
                .await
                .unwrap();
        }

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let mut neighbors = vec![Neighbor::<u64>::default(); 5];
        let res = index
            .search(
                params,
                &Quantized,
                &DefaultContext,
                query.as_slice(),
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .await
            .unwrap();

        assert_eq!(
            res.result_count, 5,
            "there are 15 points and we're asking for 5, we expect 5"
        );
        assert_eq!(*neighbors[0].id(), 3u64);
    }

    /// End-to-end insert + search where the vertex ids themselves live in the
    /// `u64` range beyond `u32::MAX`.
    ///
    /// The other `u64` tests exercise the `u64` id *type* but only ever use id
    /// *values* in `0..N`, which still fit in a `u32`; they would pass even if
    /// the provider silently truncated keys to 32 bits. Because the provider
    /// mints ids densely from `0..max_points + num_start_points` and stores them
    /// in sparse bf-trees (construction is `O(num_start_points)`, not
    /// `O(max_points)`), we can set `max_points` above `u32::MAX` and insert a
    /// handful of points at real u64-range ids without a billion-scale dataset.
    /// A truncating key path would alias these ids down into the `u32` range and
    /// corrupt the graph, so a correct nearest-neighbor result here proves the
    /// full data/quant/neighbor/search stack keys on the complete 8-byte id.
    #[tokio::test]
    async fn test_quantized_index_search_u64_high_ids() {
        let start_point = Matrix::new(Init(|| 0.0f32), 1, 5);
        let dim = 5;
        let logical_max_degree = 6;
        let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
        let metric = Metric::L2;

        // Base id above u32::MAX so every inserted vertex id (and the start
        // point at `max_points`) sits in the u64-only range. `max_points` stays
        // sparse, so this does not allocate ~4.3B slots.
        let base: u64 = (u32::MAX as u64) + 1;
        let num_points: u64 = 15;

        let provider: BfTreeProvider<f32, QuantVectorProvider, u64> = BfTreeProvider::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: base as usize + num_points as usize + 1,
                num_start_points: NonZeroUsize::new(1).unwrap(),
                dim,
                metric,
                max_degree: physical_max_degree,
                vector_provider_config: Config::default(),
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: Config::default(),
                graph_params: None,
                use_snapshot: false,
            },
            start_point.as_view(),
            create_test_quantizer(5),
        )
        .unwrap();

        // Every start point id must be beyond the u32 range for this test to
        // mean anything.
        for id in provider.starting_points().unwrap() {
            assert!(
                id > u32::MAX as u64,
                "start point id {id} should be in the u64-only range"
            );
        }

        let index_config = graph::config::Builder::new_with(
            logical_max_degree as usize,
            graph::config::MaxDegree::new(physical_max_degree as usize),
            10,
            metric.into(),
            |_| {},
        )
        .build()
        .unwrap();

        let index = Arc::new(DiskANNIndex::new(index_config, provider, None));
        let ctx = &DefaultContext;

        // Insert point k (vector `[k; 5]`) at id `base + k`, so the id carries
        // its high bits while the vector value stays comparable to the query.
        for k in 0u64..num_points {
            let id = base + k;
            let point = vec![k as f32; 5];
            index
                .insert(&Quantized, ctx, &id, point.as_slice())
                .await
                .unwrap();
        }

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let mut neighbors = vec![Neighbor::<u64>::default(); 5];
        let res = index
            .search(
                params,
                &Quantized,
                &DefaultContext,
                query.as_slice(),
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .await
            .unwrap();

        assert_eq!(
            res.result_count, 5,
            "there are 15 points and we're asking for 5, we expect 5"
        );
        // The nearest neighbor to `[3.0; 5]` is the point with value 3, stored at
        // id `base + 3`. Getting the full u64 id back (not a truncated variant)
        // confirms the id survives the round trip through the whole stack.
        assert_eq!(*neighbors[0].id(), base + 3);
        assert!(
            *neighbors[0].id() > u32::MAX as u64,
            "returned id {} must be in the u64-only range",
            neighbors[0].id()
        );
    }

    #[tokio::test]
    async fn test_quantized_index_multi_insert_search() {
        let index = create_quant_index();
        let ctx = &DefaultContext;

        let data = Matrix::new(
            Init({
                let mut row = 0usize;
                let mut col = 0usize;
                move || {
                    let val = row as f32;
                    col += 1;
                    if col == 5 {
                        col = 0;
                        row += 1;
                    }
                    val
                }
            }),
            15,
            5,
        );
        let ids: Arc<[u32]> = (0u32..15).collect::<Vec<_>>().into();
        let batch: Arc<Matrix<f32>> = Arc::new(data);
        index
            .multi_insert::<Quantized, Matrix<f32>>(Quantized, ctx, batch, ids)
            .await
            .unwrap();

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                params,
                &Quantized,
                &DefaultContext,
                query.as_slice(),
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .await
            .unwrap();

        assert_eq!(
            res.result_count, k as u32,
            "there are 15 points and we're asking for {}, we expect {}",
            5, k
        );
        let neighbor_ids: Vec<u32> = neighbors.iter().map(|n| *n.id()).collect();
        for expected in 1u32..=5 {
            assert!(
                neighbor_ids.contains(&expected),
                "expected id {expected} in results, got {neighbor_ids:?}"
            );
        }
    }

    #[tokio::test]
    async fn test_quantized_delete_and_search() {
        let index = create_quant_index();
        let ctx = &DefaultContext;

        for i in 0..15 {
            let point = vec![i as f32; 5];
            index
                .insert(&Quantized, ctx, &i, point.as_slice())
                .await
                .unwrap();
        }

        index
            .inplace_delete(Quantized, ctx, &2u32, 2, graph::InplaceDeleteMethod::OneHop)
            .await
            .unwrap();
        index
            .inplace_delete(Quantized, ctx, &4u32, 2, graph::InplaceDeleteMethod::OneHop)
            .await
            .unwrap();

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                params,
                &Quantized,
                &DefaultContext,
                query.as_slice(),
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .await
            .unwrap();

        assert_eq!(res.result_count, k as u32);
        let neighbor_ids: Vec<u32> = neighbors.iter().map(|n| *n.id()).collect();
        assert!(!neighbor_ids.contains(&2u32));
        assert!(!neighbor_ids.contains(&4u32));
    }

    fn create_full_precision_index() -> Arc<DiskANNIndex<BfTreeProvider<f32, NoStore>>> {
        let start_point = Matrix::new(Init(|| 0.0f32), 1, 5);
        let logical_max_degree = 6;
        let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
        let metric = Metric::L2;

        let provider = BfTreeProvider::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: 20,
                num_start_points: NonZeroUsize::new(1).unwrap(),
                dim: 5,
                metric,
                max_degree: physical_max_degree,
                vector_provider_config: Config::default(),
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: Config::default(),
                graph_params: None,
                use_snapshot: false,
            },
            start_point.as_view(),
            NoStore,
        )
        .unwrap();

        let index_config = graph::config::Builder::new_with(
            logical_max_degree as usize,
            graph::config::MaxDegree::new(physical_max_degree as usize),
            10,
            metric.into(),
            |_| {},
        )
        .build()
        .unwrap();

        Arc::new(DiskANNIndex::new(index_config, provider, None))
    }

    #[tokio::test]
    async fn test_full_precision_index_search() {
        let index = create_full_precision_index();
        let ctx = &DefaultContext;

        for i in 0u32..15 {
            let point = vec![i as f32; 5];
            index
                .insert(&FullPrecision, ctx, &i, point.as_slice())
                .await
                .unwrap();
        }

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                params,
                &FullPrecision,
                &DefaultContext,
                query.as_slice(),
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .await
            .unwrap();

        assert_eq!(
            res.result_count, k as u32,
            "there are 15 points and we're asking for {}, we expect {}",
            5, k
        );
        assert_eq!(*neighbors[0].id(), 3);
    }

    /// Recall-parity validation for `u64` ids using a realistically-shaped
    /// (but self-contained) dataset.
    ///
    /// Real ANN datasets ship dense `0..N` ids that all fit in a `u32`, so
    /// nothing naturally exercises id values above `u32::MAX`, and building a
    /// billion-scale dataset in a unit test is infeasible. Instead we *transpose*
    /// a modest random dataset's ids up into the u64-only range by an order-
    /// preserving offset (`row -> base + row`, `base = u32::MAX + 1`). Because the
    /// offset is a bijection that preserves id ordering, it changes only the key
    /// *values*, not the graph the algorithm builds: a correct 8-byte key path
    /// must return the exact same neighbors (by row) as the `u32` identity-mapped
    /// baseline. A path that truncated keys to 32 bits would alias the offset ids
    /// back down, corrupt the graph, and diverge from the baseline.
    ///
    /// The test therefore asserts three things:
    /// 1. every id returned by the `u64` run is above `u32::MAX` (the transpose
    ///    actually happened),
    /// 2. the `u64` and `u32` runs return identical neighbor sets per query
    ///    (recall parity — the key width is transparent to results), and
    /// 3. both runs achieve a sane recall floor against brute-force ground truth
    ///    (so the parity is between two *working* indexes, not two broken ones).
    #[tokio::test]
    async fn test_u64_id_recall_parity_on_transposed_dataset() {
        const N: usize = 1500;
        const DIM: usize = 16;
        const NUM_QUERIES: usize = 30;
        const K: usize = 10;
        const L: usize = 64;

        // Deterministic splitmix64 generator so the dataset (and thus recall) is
        // reproducible across runs and platforms without a dependency on `rand`.
        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn next_f32(&mut self) -> f32 {
                // Top 24 bits give a uniform value in [0, 1).
                (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
            }
        }

        let mut rng = SplitMix64(0x0DDB_1A5E_5EED_1234);
        let gen_vec = |rng: &mut SplitMix64| (0..DIM).map(|_| rng.next_f32()).collect::<Vec<f32>>();

        let data: Vec<Vec<f32>> = (0..N).map(|_| gen_vec(&mut rng)).collect();
        let queries: Vec<Vec<f32>> = (0..NUM_QUERIES).map(|_| gen_vec(&mut rng)).collect();

        // Exact brute-force top-K ground truth (row indices), ties broken by row.
        let l2 = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>()
        };
        let ground_truth: Vec<Vec<usize>> = queries
            .iter()
            .map(|q| {
                let mut scored: Vec<(f32, usize)> = data
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (l2(q, v), i))
                    .collect();
                scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
                scored.into_iter().take(K).map(|(_, i)| i).collect()
            })
            .collect();

        // Build a full-precision bf-tree index over id type `I`, insert every row
        // at `id_of(row)`, and return the per-query neighbor ids.
        async fn build_and_search<I, F>(
            data: &[Vec<f32>],
            queries: &[Vec<f32>],
            max_points: usize,
            id_of: F,
        ) -> Vec<Vec<I>>
        where
            I: BfTreeId,
            F: Fn(usize) -> I,
        {
            let logical_max_degree = 32usize;
            let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
            let metric = Metric::L2;
            let start_point = Matrix::new(Init(|| 0.0f32), 1, DIM);

            let provider: BfTreeProvider<f32, NoStore, I> = BfTreeProvider::new(
                BfTreeProviderParameters {
                    fp_backend: Default::default(),
                    max_points,
                    num_start_points: NonZeroUsize::new(1).unwrap(),
                    dim: DIM,
                    metric,
                    max_degree: physical_max_degree,
                    vector_provider_config: Config::default(),
                    quant_vector_provider_config: Config::default(),
                    neighbor_list_provider_config: Config::default(),
                    graph_params: None,
                    use_snapshot: false,
                },
                start_point.as_view(),
                NoStore,
            )
            .unwrap();

            let index_config = graph::config::Builder::new_with(
                logical_max_degree,
                graph::config::MaxDegree::new(physical_max_degree as usize),
                L,
                metric.into(),
                |_| {},
            )
            .build()
            .unwrap();

            let index = Arc::new(DiskANNIndex::new(index_config, provider, None));
            let ctx = &DefaultContext;

            for (row, vector) in data.iter().enumerate() {
                index
                    .insert(&FullPrecision, ctx, &id_of(row), vector.as_slice())
                    .await
                    .unwrap();
            }

            let mut results = Vec::with_capacity(queries.len());
            for query in queries {
                let params = Knn::new(L, None).unwrap();
                let mut neighbors = vec![Neighbor::<I>::default(); K];
                let res = index
                    .search(
                        params,
                        &FullPrecision,
                        ctx,
                        query.as_slice(),
                        &mut BackInserter::new(neighbors.as_mut_slice()),
                    )
                    .await
                    .unwrap();
                results.push(
                    neighbors[..res.result_count as usize]
                        .iter()
                        .map(|n| *n.id())
                        .collect(),
                );
            }
            results
        }

        // Baseline: identity mapping, dense u32 ids in 0..N.
        let u32_results = build_and_search::<u32, _>(&data, &queries, N, |row| row as u32).await;

        // Transposed: u64 ids shifted entirely above the u32 range.
        let base: u64 = (u32::MAX as u64) + 1;
        let u64_results =
            build_and_search::<u64, _>(&data, &queries, base as usize + N, |row| base + row as u64)
                .await;

        let mut recall_hits_u32 = 0usize;
        let mut recall_hits_u64 = 0usize;
        let total = NUM_QUERIES * K;

        for qi in 0..NUM_QUERIES {
            // Map both id spaces back to row indices.
            let mut rows_u32: Vec<usize> = u32_results[qi].iter().map(|&id| id as usize).collect();
            let mut rows_u64: Vec<usize> = Vec::with_capacity(u64_results[qi].len());
            for &id in &u64_results[qi] {
                assert!(
                    id > u32::MAX as u64,
                    "query {qi}: transposed id {id} must live in the u64-only range"
                );
                rows_u64.push((id - base) as usize);
            }

            // Recall parity: the key width must be transparent to the results.
            let mut sorted_u32 = rows_u32.clone();
            let mut sorted_u64 = rows_u64.clone();
            sorted_u32.sort_unstable();
            sorted_u64.sort_unstable();
            assert_eq!(
                sorted_u32, sorted_u64,
                "query {qi}: u64-transposed run returned a different neighbor set than the u32 baseline"
            );

            // Recall against brute-force ground truth for both runs.
            let gt: std::collections::HashSet<usize> = ground_truth[qi].iter().copied().collect();
            rows_u32.retain(|r| gt.contains(r));
            rows_u64.retain(|r| gt.contains(r));
            recall_hits_u32 += rows_u32.len();
            recall_hits_u64 += rows_u64.len();
        }

        let recall_u32 = recall_hits_u32 as f64 / total as f64;
        let recall_u64 = recall_hits_u64 as f64 / total as f64;

        assert_eq!(
            recall_hits_u32, recall_hits_u64,
            "recall must be identical between the u32 baseline and the u64-transposed run"
        );
        assert!(
            recall_u64 > 0.8,
            "recall floor not met (u32={recall_u32:.4}, u64={recall_u64:.4}); \
             parity is only meaningful between two working indexes"
        );
    }

    #[tokio::test]
    async fn test_full_precision_delete_and_search() {
        let index = create_full_precision_index();
        let ctx = &DefaultContext;

        for i in 0u32..15 {
            let point = vec![i as f32; 5];
            index
                .insert(&FullPrecision, ctx, &i, point.as_slice())
                .await
                .unwrap();
        }

        index
            .inplace_delete(
                FullPrecision,
                ctx,
                &2u32,
                2,
                graph::InplaceDeleteMethod::OneHop,
            )
            .await
            .unwrap();
        index
            .inplace_delete(
                FullPrecision,
                ctx,
                &4u32,
                2,
                graph::InplaceDeleteMethod::OneHop,
            )
            .await
            .unwrap();

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                params,
                &FullPrecision,
                &DefaultContext,
                query.as_slice(),
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .await
            .unwrap();

        assert_eq!(res.result_count, k as u32);
        let neighbor_ids: Vec<u32> = neighbors.iter().map(|n| *n.id()).collect();
        assert!(!neighbor_ids.contains(&2u32));
        assert!(!neighbor_ids.contains(&4u32));
    }

    #[tokio::test]
    async fn test_data_provider_and_delete_interface() {
        let ctx = &DefaultContext;
        let num_start_points = 2;
        let dim = 5;
        let start_points = Matrix::try_from(
            vec![0.0f32; dim]
                .into_iter()
                .chain(vec![0.5f32; dim])
                .collect::<Box<[_]>>(),
            num_start_points,
            dim,
        )
        .unwrap();

        let provider = BfTreeProvider::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: 10,
                num_start_points: NonZeroUsize::new(num_start_points).unwrap(),
                dim,
                metric: Metric::L2,
                max_degree: 64,
                vector_provider_config: Config::default(),
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: Config::default(),
                graph_params: None,
                use_snapshot: false,
            },
            start_points.as_view(),
            NoStore,
        )
        .unwrap();

        // Iterator
        //
        assert!((&provider).into_iter().eq(0u32..(10 + 2)));

        let iter = provider.iter();

        // Insert vectors so they exist in the bf_tree (hard-delete checks presence)
        for i in iter.clone() {
            let vector: Vec<f32> = (0..5).map(|j| (i * 5 + j) as f32).collect();
            provider.set_element(ctx, &i, &vector).await.unwrap();
        }

        for i in iter.clone() {
            assert_eq!(provider.to_external_id(ctx, i).unwrap(), i);
            assert_eq!(provider.to_internal_id(ctx, &i).unwrap(), i);
            assert_eq!(
                provider.status_by_internal_id(ctx, i).await.unwrap(),
                ElementStatus::Valid
            );
            assert_eq!(
                provider.status_by_external_id(ctx, &i).await.unwrap(),
                ElementStatus::Valid
            );

            // Delete by external ID.
            //
            provider.delete(ctx, &i).await.unwrap();
            assert_eq!(
                provider.status_by_internal_id(ctx, i).await.unwrap(),
                ElementStatus::Deleted
            );
            assert_eq!(
                provider.status_by_external_id(ctx, &i).await.unwrap(),
                ElementStatus::Deleted
            );
        }

        // With hard deletes, `release` is a no-op (data is permanently removed).
        // Verify that released IDs remain deleted.
        for i in iter.clone() {
            provider.release(ctx, i).await.unwrap();
            assert_eq!(
                provider.status_by_internal_id(ctx, i).await.unwrap(),
                ElementStatus::Deleted
            );
        }

        // out-of-bound set-element fails.
        //
        assert!(provider
            .set_element(ctx, &100, &[1.0, 2.0, 3.0, 4.0])
            .await
            .is_err());
    }

    /// This functionality test targets scenarios of empty neighbor lists and ensures:
    /// 1. A new vector's neighbor list is empty
    /// 2. A vector's neighbor list could be set to empty
    /// 3. A non-existant vector's neighbor list is empty
    ///
    #[tokio::test]
    async fn test_empty_neighbor_list() {
        let num_points = 100u32;
        let ctx = &DefaultContext;

        let num_start_points = 2;
        let dim = 3;
        let start_points = Matrix::new(Init(|| 0.0f32), num_start_points, dim);

        let provider = BfTreeProvider::<f32, _>::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: num_points as usize,
                num_start_points: NonZeroUsize::new(num_start_points).unwrap(),
                dim,
                metric: Metric::L2,
                max_degree: 64,
                vector_provider_config: Config::default(),
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: Config::default(),
                graph_params: None,
                use_snapshot: false,
            },
            start_points.as_view(),
            NoStore,
        )
        .unwrap();

        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);

        // Insert new vectors without neighbors and empty neighbor list is
        // expected for each newly inserted vector
        //
        for i in 0..num_points {
            let vector = vec![i as f32, (i + 1) as f32, (i + 2) as f32];
            provider.set_element(ctx, &i, &vector).await.unwrap();

            // First attempt should return empty
            let mut out = AdjacencyList::new();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut out)
                .unwrap();
            assert!(out.is_empty());

            // After we set the empty neighbor list, our attempt should succeed
            scratch.write_neighbors(i, &[]).unwrap();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut out)
                .unwrap();

            assert!(out.is_empty());
        }

        // Add a non-empty neighbor list for a vector and then set it to empty
        // In the end, an empty neighbor list is expected for the vector
        //
        for i in 0..num_points {
            let mut out = AdjacencyList::new();
            let neighbors = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
            scratch.write_neighbors(i, &neighbors).unwrap();

            provider
                .neighbor_provider
                .get_neighbors(i, &mut out)
                .unwrap();

            assert_eq!(&*out, &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]); // len = 10

            scratch.write_neighbors(i, &[]).unwrap();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut out)
                .unwrap();

            assert!(out.is_empty());
        }

        // Non-existant vectors have empty neighbor lists
        //
        let mut out = AdjacencyList::from_iter_untrusted([10, 20, 30, 40, 50, 60, 70, 80, 90, 100]); // len = 10

        // Accessing a vector with no stored neighbor list yet succeeds and
        // yields an empty list (lazy initialization via bf-tree `NotFound`).
        provider
            .neighbor_provider
            .get_neighbors(200, &mut out)
            .unwrap();
        assert!(out.is_empty());
    }

    ///////////////////////////////////////////////
    // SaveWith/LoadWith Tests for BfTree-based //
    ///////////////////////////////////////////////

    use tempfile::tempdir;

    /// Test saving and loading of BfTreeProvider without quantization, including deleted vertices
    #[tokio::test]
    async fn test_bf_tree_provider_save_load_no_quant() {
        let num_points = 50usize;
        let dim = 4usize;
        let max_degree = 32u32;
        let num_start_points = NonZeroUsize::new(2).unwrap();
        let ctx = &DefaultContext;

        // Create a temporary directory for test files
        let temp_dir = tempdir().unwrap();
        let temp_path = temp_dir.path();

        let prefix = temp_path
            .join("test_bf_tree_provider")
            .to_string_lossy()
            .to_string();
        // Create configs with storage backends
        let vector_path = BfTreePaths::vectors_bftree(&prefix);
        let neighbor_path = BfTreePaths::neighbors_bftree(&prefix);

        let bytes_vector = 1024 * 1024;
        let mut vector_config = Config::new(&vector_path, bytes_vector);
        vector_config.leaf_page_size(8192);
        vector_config.cb_max_record_size(1024);
        vector_config.storage_backend(bf_tree::StorageBackend::Std);
        vector_config.use_snapshot(true);

        let bytes_neighbor = 1024 * 1024;
        let mut neighbor_config = Config::new(&neighbor_path, bytes_neighbor);
        neighbor_config.storage_backend(bf_tree::StorageBackend::Std);
        neighbor_config.use_snapshot(true);

        // Create provider parameters
        let params = BfTreeProviderParameters {
            fp_backend: Default::default(),
            max_points: num_points,
            num_start_points,
            dim,
            metric: Metric::L2,
            max_degree,
            vector_provider_config: vector_config.clone(),
            quant_vector_provider_config: Config::default(),
            neighbor_list_provider_config: neighbor_config.clone(),
            graph_params: None,
            use_snapshot: true,
        };

        let start_points = Matrix::new(Init(|| 0.0f32), num_start_points.into(), dim);

        // Create provider
        let provider =
            BfTreeProvider::<f32, NoStore>::new(params.clone(), start_points.as_view(), NoStore)
                .unwrap();

        // Populate provider with vectors
        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider
                .set_element(ctx, &(i as u32), &vector)
                .await
                .unwrap();
        }

        // Populate provider with neighbor lists
        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u32 {
            let neighbors: Vec<u32> = (0..std::cmp::min(i, max_degree))
                .map(|j| (i + j) % num_points as u32)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }

        assert_eq!(vector_config.get_leaf_page_size(), 8192);
        assert_eq!(vector_config.get_cb_max_record_size(), 1024);

        let storage = FileStorageProvider;

        // Save to a different prefix to exercise the snapshot copy logic
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("saved_bf_tree_provider")
            .to_string_lossy()
            .to_string();
        provider.save_with(&storage, &save_prefix).await.unwrap();

        // Load using trait method (includes delete bitmap)
        let loaded_provider = BfTreeProvider::<f32, NoStore>::load_with(&storage, &save_prefix)
            .await
            .unwrap();

        // Verify vectors
        for i in 0..num_points as u32 {
            let original = provider.full_vectors.get_vector_sync(i as usize).unwrap();
            let loaded = loaded_provider
                .full_vectors
                .get_vector_sync(i as usize)
                .unwrap();
            assert_eq!(original, loaded, "Vector mismatch at index {}", i);
        }

        // Verify neighbor lists
        for i in 0..num_points as u32 {
            let mut original_list = AdjacencyList::new();
            let mut loaded_list = AdjacencyList::new();

            provider
                .neighbor_provider
                .get_neighbors(i, &mut original_list)
                .unwrap();
            loaded_provider
                .neighbor_provider
                .get_neighbors(i, &mut loaded_list)
                .unwrap();

            assert_eq!(
                &*original_list, &*loaded_list,
                "Neighbor list mismatch at index {}",
                i
            );
        }

        // Cleanup is automatic when temp_dir goes out of scope
    }

    /// Test saving and loading of BfTreeProvider with quantization, including deleted vertices
    #[tokio::test]
    async fn test_bf_tree_provider_save_load_quant() {
        let num_points = 50usize;
        let dim = 8usize;
        let max_degree = 32u32;
        let num_start_points = NonZeroUsize::new(2).unwrap();
        let ctx = &DefaultContext;

        // Create a temporary directory for test files
        let temp_dir = tempdir().unwrap();
        let temp_path = temp_dir.path();

        let prefix = temp_path
            .join("test_bf_tree_provider_quant")
            .to_string_lossy()
            .to_string();
        // Create configs with storage backends
        let vector_path = BfTreePaths::vectors_bftree(&prefix);
        let neighbor_path = BfTreePaths::neighbors_bftree(&prefix);
        let quant_path = BfTreePaths::quant_bftree(&prefix);

        let bytes_vector = 1024 * 1024;
        let mut vector_config = Config::new(&vector_path, bytes_vector);
        vector_config.storage_backend(bf_tree::StorageBackend::Std);
        vector_config.use_snapshot(true);

        let bytes_neighbor = 1024 * 1024;
        let mut neighbor_config = Config::new(&neighbor_path, bytes_neighbor);
        neighbor_config.storage_backend(bf_tree::StorageBackend::Std);
        neighbor_config.use_snapshot(true);

        let bytes_quant = 1024 * 1024;
        let mut quant_config = Config::new(&quant_path, bytes_quant);
        quant_config.storage_backend(bf_tree::StorageBackend::Std);
        quant_config.use_snapshot(true);

        // Create spherical quantizer
        let quantizer = create_test_quantizer(dim);

        // Create provider parameters
        let params = BfTreeProviderParameters {
            fp_backend: Default::default(),
            max_points: num_points,
            num_start_points,
            dim,
            metric: Metric::L2,
            max_degree,
            vector_provider_config: vector_config.clone(),
            quant_vector_provider_config: quant_config.clone(),
            neighbor_list_provider_config: neighbor_config.clone(),
            graph_params: None,
            use_snapshot: true,
        };

        let start_points = Matrix::new(Init(|| 0.0f32), num_start_points.into(), dim);
        // Create provider with quantization
        let provider = BfTreeProvider::<f32, QuantVectorProvider>::new(
            params.clone(),
            start_points.as_view(),
            quantizer,
        )
        .unwrap();

        // Populate provider with vectors
        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider
                .set_element(ctx, &(i as u32), &vector)
                .await
                .unwrap();
        }

        // Populate provider with neighbor lists
        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u32 {
            let neighbors: Vec<u32> = (0..std::cmp::min(i, max_degree))
                .map(|j| (i + j) % num_points as u32)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }

        let storage = FileStorageProvider;

        // Save to a different prefix to exercise the snapshot copy logic
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("saved_bf_tree_provider_quant")
            .to_string_lossy()
            .to_string();
        provider.save_with(&storage, &save_prefix).await.unwrap();

        // Load using trait method (includes delete bitmap and quantization)
        let loaded_provider =
            BfTreeProvider::<f32, QuantVectorProvider>::load_with(&storage, &save_prefix)
                .await
                .unwrap();

        // Verify quantizer properties match after round-trip
        assert_eq!(
            provider.quant_vectors.quantizer.full_dim(),
            loaded_provider.quant_vectors.quantizer.full_dim(),
            "Quantizer full_dim mismatch"
        );
        assert_eq!(
            provider.quant_vectors.quantizer.bytes(),
            loaded_provider.quant_vectors.quantizer.bytes(),
            "Quantizer bytes mismatch"
        );
        assert_eq!(
            provider.quant_vectors.quantizer.nbits(),
            loaded_provider.quant_vectors.quantizer.nbits(),
            "Quantizer nbits mismatch"
        );

        // Verify vectors
        for i in 0..num_points as u32 {
            let original = provider.full_vectors.get_vector_sync(i as usize).unwrap();
            let loaded = loaded_provider
                .full_vectors
                .get_vector_sync(i as usize)
                .unwrap();
            assert_eq!(original, loaded, "Vector mismatch at index {}", i);
        }

        // Verify quantized vectors
        for i in 0..num_points as u32 {
            let original = provider.quant_vectors.get_vector_sync(i as usize).unwrap();
            let loaded = loaded_provider
                .quant_vectors
                .get_vector_sync(i as usize)
                .unwrap();
            assert_eq!(original, loaded, "Quant vector mismatch at index {}", i);
        }

        // Verify neighbor lists
        for i in 0..num_points as u32 {
            let mut original_list = AdjacencyList::new();
            let mut loaded_list = AdjacencyList::new();

            provider
                .neighbor_provider
                .get_neighbors(i, &mut original_list)
                .unwrap();
            loaded_provider
                .neighbor_provider
                .get_neighbors(i, &mut loaded_list)
                .unwrap();

            assert_eq!(
                &*original_list, &*loaded_list,
                "Neighbor list mismatch at index {}",
                i
            );
        }

        // Cleanup is automatic when temp_dir goes out of scope
    }

    /// Test saving an in-memory (no disk) BfTreeProvider without quantization and loading it back.
    #[tokio::test]
    async fn test_bf_tree_provider_memory_save_load_no_quant() {
        let num_points = 20usize;
        let dim = 4usize;
        let max_degree = 16u32;
        let num_start_points = NonZeroUsize::new(1).unwrap();
        let ctx = &DefaultContext;

        let mut vector_config = Config::default();
        vector_config.use_snapshot(true);
        let mut neighbor_config = Config::default();
        neighbor_config.use_snapshot(true);

        let start_points = Matrix::new(Init(|| 0.0f32), num_start_points.into(), dim);
        // In-memory config (no file path needed)
        let provider = BfTreeProvider::<f32, NoStore>::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: num_points,
                num_start_points,
                dim,
                metric: Metric::L2,
                max_degree,
                vector_provider_config: vector_config,
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: neighbor_config,
                graph_params: None,
                use_snapshot: true,
            },
            start_points.as_view(),
            NoStore,
        )
        .unwrap();

        // Populate vectors and neighbors
        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider
                .set_element(ctx, &(i as u32), &vector)
                .await
                .unwrap();
        }
        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u32 {
            let neighbors: Vec<u32> = (0..std::cmp::min(i, max_degree))
                .map(|j| (i + j) % num_points as u32)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }

        // Delete a couple of vectors
        provider.delete(ctx, &3u32).await.unwrap();
        provider.delete(ctx, &7u32).await.unwrap();

        // Save to disk from in-memory
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("mem_no_quant")
            .to_string_lossy()
            .to_string();
        let storage = FileStorageProvider;
        provider.save_with(&storage, &save_prefix).await.unwrap();

        // Load back
        let loaded = BfTreeProvider::<f32, NoStore>::load_with(&storage, &save_prefix)
            .await
            .unwrap();

        // Verify vectors
        for i in 0..num_points as u32 {
            if i == 3 || i == 7 {
                continue;
            }
            assert_eq!(
                provider.full_vectors.get_vector_sync(i as usize).unwrap(),
                loaded.full_vectors.get_vector_sync(i as usize).unwrap(),
                "Vector mismatch at {}",
                i
            );
        }

        // Verify neighbors
        for i in 0..num_points as u32 {
            let mut orig = AdjacencyList::new();
            let mut load = AdjacencyList::new();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut orig)
                .unwrap();
            loaded
                .neighbor_provider
                .get_neighbors(i, &mut load)
                .unwrap();
            assert_eq!(&*orig, &*load, "Neighbor mismatch at {}", i);
        }

        // Verify deletes
        assert_eq!(
            loaded.status_by_internal_id(ctx, 3).await.unwrap(),
            ElementStatus::Deleted
        );
        assert_eq!(
            loaded.status_by_internal_id(ctx, 7).await.unwrap(),
            ElementStatus::Deleted
        );
        assert_eq!(
            loaded.status_by_internal_id(ctx, 0).await.unwrap(),
            ElementStatus::Valid
        );
    }

    /// Test saving an in-memory BfTreeProvider with PQ quantization and loading it back.
    #[tokio::test]
    async fn test_bf_tree_provider_memory_save_load_quant() {
        let num_points = 20usize;
        let dim = 8usize;
        let max_degree = 16u32;
        let num_start_points = NonZeroUsize::new(1).unwrap();
        let ctx = &DefaultContext;

        let quantizer = create_test_quantizer(dim);
        let mut vector_config = Config::default();
        vector_config.use_snapshot(true);
        let mut neighbor_config = Config::default();
        neighbor_config.use_snapshot(true);
        let mut quant_config = Config::default();
        quant_config.use_snapshot(true);

        let start_points = Matrix::new(Init(|| 0.0f32), num_start_points.into(), dim);
        let provider = BfTreeProvider::<f32, QuantVectorProvider>::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: num_points,
                num_start_points,
                dim,
                metric: Metric::L2,
                max_degree,
                vector_provider_config: vector_config,
                quant_vector_provider_config: quant_config,
                neighbor_list_provider_config: neighbor_config,
                graph_params: None,
                use_snapshot: true,
            },
            start_points.as_view(),
            quantizer,
        )
        .unwrap();

        // Populate vectors and neighbors
        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider
                .set_element(ctx, &(i as u32), &vector)
                .await
                .unwrap();
        }
        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u32 {
            let neighbors: Vec<u32> = (0..std::cmp::min(i, max_degree))
                .map(|j| (i + j) % num_points as u32)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }

        provider.delete(ctx, &2u32).await.unwrap();

        // Save to disk from in-memory
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("mem_quant")
            .to_string_lossy()
            .to_string();
        let storage = FileStorageProvider;
        provider.save_with(&storage, &save_prefix).await.unwrap();

        // Load back
        let loaded = BfTreeProvider::<f32, QuantVectorProvider>::load_with(&storage, &save_prefix)
            .await
            .unwrap();

        // Verify full vectors (skip deleted id 2)
        for i in 0..num_points as u32 {
            if i == 2 {
                continue;
            }
            assert_eq!(
                provider.full_vectors.get_vector_sync(i as usize).unwrap(),
                loaded.full_vectors.get_vector_sync(i as usize).unwrap(),
                "Vector mismatch at {}",
                i
            );
        }

        // Verify quant vectors (skip deleted id 2)
        for i in 0..num_points as u32 {
            if i == 2 {
                continue;
            }
            assert_eq!(
                provider.quant_vectors.get_vector_sync(i as usize).unwrap(),
                loaded.quant_vectors.get_vector_sync(i as usize).unwrap(),
                "Quant vector mismatch at {}",
                i
            );
        }

        // Verify neighbors (skip deleted id 2)
        for i in 0..num_points as u32 {
            if i == 2 {
                continue;
            }
            let mut orig = AdjacencyList::new();
            let mut load = AdjacencyList::new();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut orig)
                .unwrap();
            loaded
                .neighbor_provider
                .get_neighbors(i, &mut load)
                .unwrap();
            assert_eq!(&*orig, &*load, "Neighbor mismatch at {}", i);
        }

        // Verify delete
        assert_eq!(
            loaded.status_by_internal_id(ctx, 2).await.unwrap(),
            ElementStatus::Deleted
        );
        assert_eq!(
            loaded.status_by_internal_id(ctx, 0).await.unwrap(),
            ElementStatus::Valid
        );
    }

    #[test]
    fn test_validate_rejects_undersized_vector_config() {
        // 1536 * 4 = 6144 bytes + 8-byte key = 6152 bytes needed
        let result = VectorProvider::<f32>::new_with_config(
            100,
            1536,
            1,
            Config::default(), // cb_max_record_size = 1952
        );
        let err = result.err().expect("should fail").to_string();
        assert!(
            err.contains("vector_provider"),
            "should name the failing config; got: {err}"
        );
        assert!(
            err.contains("6152"),
            "should state the required size; got: {err}"
        );
    }

    #[test]
    fn test_validate_rejects_undersized_neighbor_config() {
        // max_degree=500 → value = (500+1)*4 = 2004 bytes + 4-byte key = 2008 bytes
        let mut neighbor_config = Config::default();
        neighbor_config.cb_max_record_size(1952);

        let result = NeighborProvider::<u32>::new_with_config(500, neighbor_config);
        let err = result.err().expect("should fail").to_string();
        assert!(
            err.contains("neighbor_provider"),
            "should name the failing config; got: {err}"
        );
    }

    #[test]
    fn test_validate_accepts_valid_config() {
        // dim=128, f32 → key=8 + value=512 = 520 bytes, fits default 1952
        if let Err(e) = VectorProvider::<f32>::new_with_config(100, 128, 1, Config::default()) {
            panic!("VectorProvider should succeed: {e}");
        }
        // max_degree=64 → key=4 + value=(64+1)*4 = 264 bytes, fits default 1952
        if let Err(e) = NeighborProvider::<u32>::new_with_config(64, Config::default()) {
            panic!("NeighborProvider should succeed: {e}");
        }
    }

    /// A `u64`-id provider must round-trip through save/load with the wider on-disk
    /// neighbor format, and loading the same bytes with a mismatched id width must fail.
    #[tokio::test]
    async fn test_bf_tree_provider_save_load_u64_ids() {
        let num_points = 16usize;
        let dim = 4usize;
        let max_degree = 16u32;
        let num_start_points = NonZeroUsize::new(2).unwrap();
        let ctx = &DefaultContext;

        let temp_dir = tempdir().unwrap();
        let prefix = temp_dir
            .path()
            .join("u64_provider")
            .to_string_lossy()
            .to_string();

        let mut vector_config = Config::new(BfTreePaths::vectors_bftree(&prefix), 1024 * 1024);
        vector_config.storage_backend(bf_tree::StorageBackend::Std);
        vector_config.use_snapshot(true);

        let mut neighbor_config = Config::new(BfTreePaths::neighbors_bftree(&prefix), 1024 * 1024);
        neighbor_config.storage_backend(bf_tree::StorageBackend::Std);
        neighbor_config.use_snapshot(true);

        let params = BfTreeProviderParameters {
            fp_backend: Default::default(),
            max_points: num_points,
            num_start_points,
            dim,
            metric: Metric::L2,
            max_degree,
            vector_provider_config: vector_config,
            quant_vector_provider_config: Config::default(),
            neighbor_list_provider_config: neighbor_config,
            graph_params: None,
            use_snapshot: true,
        };

        let start_points = Matrix::new(Init(|| 0.0f32), num_start_points.into(), dim);
        let provider =
            BfTreeProvider::<f32, NoStore, u64>::new(params, start_points.as_view(), NoStore)
                .unwrap();

        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider
                .set_element(ctx, &(i as u64), &vector)
                .await
                .unwrap();
        }

        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u64 {
            let neighbors: Vec<u64> = (0..std::cmp::min(i, max_degree as u64))
                .map(|j| (i + j) % num_points as u64)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }
        drop(scratch);

        let storage = FileStorageProvider;
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("saved_u64_provider")
            .to_string_lossy()
            .to_string();
        provider.save_with(&storage, &save_prefix).await.unwrap();

        let loaded = BfTreeProvider::<f32, NoStore, u64>::load_with(&storage, &save_prefix)
            .await
            .unwrap();

        for i in 0..num_points as u64 {
            let mut original_list = AdjacencyList::new();
            let mut loaded_list = AdjacencyList::new();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut original_list)
                .unwrap();
            loaded
                .neighbor_provider
                .get_neighbors(i, &mut loaded_list)
                .unwrap();
            assert_eq!(&*original_list, &*loaded_list, "neighbor mismatch at {i}");
        }

        // Loading a u64-saved index as u32 must be rejected, not silently misinterpreted.
        let mismatch = BfTreeProvider::<f32, NoStore, u32>::load_with(&storage, &save_prefix).await;
        assert!(
            mismatch.is_err(),
            "loading a u64 index with a u32 id type must fail"
        );
    }

    /// Constructing a provider whose vertex count cannot be represented by the id type
    /// must fail eagerly rather than silently truncate ids.
    #[tokio::test]
    async fn test_new_rejects_capacity_exceeding_id_type() {
        let dim = 4usize;
        let num_start_points = NonZeroUsize::new(1).unwrap();
        let start_points = Matrix::new(Init(|| 0.0f32), num_start_points.into(), dim);

        let params = BfTreeProviderParameters {
            fp_backend: Default::default(),
            // Largest index would be u32::MAX + 1, which a u32 id cannot hold.
            max_points: u32::MAX as usize + 2,
            num_start_points,
            dim,
            metric: Metric::L2,
            max_degree: 8,
            vector_provider_config: Config::default(),
            quant_vector_provider_config: Config::default(),
            neighbor_list_provider_config: Config::default(),
            graph_params: None,
            use_snapshot: false,
        };

        let result =
            BfTreeProvider::<f32, NoStore, u32>::new(params, start_points.as_view(), NoStore);
        assert!(
            result.is_err(),
            "u32 provider must reject a capacity exceeding u32::MAX"
        );
    }

    // ---- quantized-code array cache ------------------------------------------------------------

    fn create_quant_index_with_cache(
        cache: bool,
        max_points: usize,
    ) -> Arc<DiskANNIndex<BfTreeProvider<f32, QuantVectorProvider>>> {
        let dim = 5;
        let start_point = Matrix::new(Init(|| 0.0f32), 1, dim);
        let logical_max_degree = 6;
        let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
        let metric = Metric::L2;

        let mut provider = BfTreeProvider::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points,
                num_start_points: NonZeroUsize::new(1).unwrap(),
                dim,
                metric,
                max_degree: physical_max_degree,
                vector_provider_config: Config::default(),
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: Config::default(),
                graph_params: None,
                use_snapshot: false,
            },
            start_point.as_view(),
            create_test_quantizer(dim),
        )
        .unwrap();
        if cache {
            provider.enable_quant_cache().unwrap();
            assert!(provider.quant_cache_enabled());
            assert!(provider.quant_cache_bytes() > 0);
        } else {
            assert!(!provider.quant_cache_enabled());
            assert_eq!(provider.quant_cache_bytes(), 0);
        }

        let index_config = graph::config::Builder::new_with(
            logical_max_degree as usize,
            graph::config::MaxDegree::new(physical_max_degree as usize),
            10,
            metric.into(),
            |_| {},
        )
        .build()
        .unwrap();

        Arc::new(DiskANNIndex::new(index_config, provider, None))
    }

    fn cache_test_point(i: u32) -> Vec<f32> {
        // Deterministic, spread-out points.
        (0..5)
            .map(|j| ((i * 37 + j * 11) % 23) as f32 * 0.5 - 5.0)
            .collect()
    }

    /// Asserts that every slot reads the same through the cache as straight from the bf-tree.
    fn assert_cache_matches_bftree(provider: &BfTreeProvider<f32, QuantVectorProvider>) {
        let q = &provider.quant_vectors;
        let n = provider.full_vectors.total();
        let bytes = q.quantizer.bytes();
        let (mut a, mut b) = (vec![0u8; bytes], vec![0u8; bytes]);
        for i in 0..n {
            let via_cache = q.get_vector_into(i, &mut a);
            let via_tree = q.read_bftree_into(i, &mut b);
            match (via_cache, via_tree) {
                (Ok(()), Ok(())) => assert_eq!(a, b, "code mismatch at slot {i}"),
                (Err(RankedError::Transient(x)), Err(RankedError::Transient(y))) => {
                    assert_eq!(
                        format!("{:?}", x.err),
                        format!("{:?}", y.err),
                        "status mismatch at slot {i}"
                    )
                }
                (x, y) => panic!("slot {i}: cache {x:?} vs bf-tree {y:?}"),
            }
        }
    }

    async fn search_ids(
        index: &DiskANNIndex<BfTreeProvider<f32, QuantVectorProvider>>,
        query: &[f32],
        k: usize,
    ) -> Vec<(u32, f32)> {
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                Knn::new(20, None).unwrap(),
                &Quantized,
                &DefaultContext,
                query,
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .await
            .unwrap();
        neighbors
            .iter()
            .take(res.result_count as usize)
            .map(|n| (*n.id(), *n.distance()))
            .collect()
    }

    /// With identical inserts, an index with the cache returns exactly what the bf-tree-only
    /// index returns (same graph, same codes, same distances).
    #[tokio::test]
    async fn test_quant_cache_search_matches_bftree() {
        let plain = create_quant_index_with_cache(false, 60);
        let cached = create_quant_index_with_cache(true, 60);
        let ctx = &DefaultContext;

        for i in 0..50u32 {
            let p = cache_test_point(i);
            plain
                .insert(&Quantized, ctx, &i, p.as_slice())
                .await
                .unwrap();
            cached
                .insert(&Quantized, ctx, &i, p.as_slice())
                .await
                .unwrap();
        }
        assert_cache_matches_bftree(cached.provider());

        for qi in 0..10u32 {
            let q = cache_test_point(qi * 7 + 3);
            let a = search_ids(&plain, &q, 5).await;
            let b = search_ids(&cached, &q, 5).await;
            assert_eq!(a.len(), 5);
            assert_eq!(a, b, "query {qi}");
        }
    }

    /// Deletes are hidden from searches and liveness, and a re-inserted slot serves its new code.
    #[tokio::test]
    async fn test_quant_cache_delete_and_reinsert() {
        let index = create_quant_index_with_cache(true, 20);
        let ctx = &DefaultContext;

        for i in 0..15u32 {
            let point = vec![i as f32; 5];
            index
                .insert(&Quantized, ctx, &i, point.as_slice())
                .await
                .unwrap();
        }
        for id in [2u32, 4] {
            index
                .inplace_delete(Quantized, ctx, &id, 2, graph::InplaceDeleteMethod::OneHop)
                .await
                .unwrap();
        }
        let provider = index.provider();
        assert_cache_matches_bftree(provider);
        assert_eq!(
            provider.status_by_internal_id(ctx, 2).await.unwrap(),
            ElementStatus::Deleted
        );
        assert_eq!(
            provider.status_by_internal_id(ctx, 3).await.unwrap(),
            ElementStatus::Valid
        );

        let ids: Vec<u32> = search_ids(&index, &[3.0; 5], 5)
            .await
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert!(!ids.contains(&2) && !ids.contains(&4), "{ids:?}");

        // Reuse slot 2 for a different vector.
        let point = vec![100.0f32; 5];
        index
            .insert(&Quantized, ctx, &2u32, point.as_slice())
            .await
            .unwrap();
        assert_cache_matches_bftree(index.provider());
        assert_eq!(
            index
                .provider()
                .status_by_internal_id(ctx, 2)
                .await
                .unwrap(),
            ElementStatus::Valid
        );
        let best = search_ids(&index, &[100.0; 5], 1).await;
        assert_eq!(best[0].0, 2);
    }

    /// After a save and load, enabling the cache fills it from the loaded quant bf-tree,
    /// including deleted slots.
    #[tokio::test]
    async fn test_quant_cache_after_load() {
        let num_points = 20usize;
        let dim = 8usize;
        let ctx = &DefaultContext;
        let mut vector_config = Config::default();
        vector_config.use_snapshot(true);
        let mut neighbor_config = Config::default();
        neighbor_config.use_snapshot(true);
        let mut quant_config = Config::default();
        quant_config.use_snapshot(true);

        let start_points = Matrix::new(Init(|| 0.0f32), 1, dim);
        let provider = BfTreeProvider::<f32, QuantVectorProvider>::new(
            BfTreeProviderParameters {
                fp_backend: Default::default(),
                max_points: num_points,
                num_start_points: NonZeroUsize::new(1).unwrap(),
                dim,
                metric: Metric::L2,
                max_degree: 16,
                vector_provider_config: vector_config,
                quant_vector_provider_config: quant_config,
                neighbor_list_provider_config: neighbor_config,
                graph_params: None,
                use_snapshot: true,
            },
            start_points.as_view(),
            create_test_quantizer(dim),
        )
        .unwrap();
        for i in 0..num_points {
            let v: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider.set_element(ctx, &(i as u32), &v).await.unwrap();
        }
        provider.delete(ctx, &2u32).await.unwrap();

        let save_dir = tempdir().unwrap();
        let prefix = save_dir
            .path()
            .join("cache_q")
            .to_string_lossy()
            .to_string();
        let storage = FileStorageProvider;
        provider.save_with(&storage, &prefix).await.unwrap();

        let mut loaded = BfTreeProvider::<f32, QuantVectorProvider>::load_with(&storage, &prefix)
            .await
            .unwrap();
        loaded.enable_quant_cache().unwrap();
        assert!(loaded.quant_cache_enabled());
        assert_cache_matches_bftree(&loaded);
        for i in 0..num_points {
            if i == 2 {
                continue;
            }
            assert_eq!(
                provider.quant_vectors.get_vector_sync(i).unwrap(),
                loaded.quant_vectors.get_vector_sync(i).unwrap(),
                "quant code mismatch at {i}"
            );
        }
        assert_eq!(
            loaded.status_by_internal_id(ctx, 2).await.unwrap(),
            ElementStatus::Deleted
        );
        assert_eq!(
            loaded.status_by_internal_id(ctx, 0).await.unwrap(),
            ElementStatus::Valid
        );
    }
}
