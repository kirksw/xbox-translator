//! The host GPU: one D3D12 device, two queues (`crate::queues`: the title's
//! graphics queue and the layer's own work on one, the title's compute
//! queues on the other), and a window to present on.
//!
//! Submissions are sent ahead and land on a thread of their own ([`late`]);
//! in the timing run every submission is waited for, so CPU and GPU never
//! overlap there.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Devices::Display::{
    DISPLAYCONFIG_ADAPTER_NAME, DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME, DISPLAYCONFIG_DEVICE_INFO_HEADER,
    DisplayConfigGetDeviceInfo,
};
use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

use crate::askwhy::{Ask, Who};
use crate::hostmem::Pool;
use crate::pipeline::{WindowsIdentity, set_windows_identity};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// The render target slots of a thread's own view heap ([`Host::rtv`]):
/// as many as a list binds at once.
const TARGET_SLOTS: u32 = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;

/// A thread's own host target views ([`Host::rtv`], [`Host::dsv`]):
/// [`TARGET_SLOTS`] render target slots and one depth slot, in heaps made
/// at the thread's first view. A view lives only until the command that
/// names it is recorded (`OMSetRenderTargets` or a `Clear*View`: D3D12
/// copies the descriptors at that call), and only the thread that owns a
/// slot writes it, so no other thread's view can take its place between
/// the making and the recording. Every caller records before it makes
/// another view at the same slot: the targets of a draw take one slot each,
/// by their place; a clear and a layer pass make one view and record it at
/// once. The heaps are released when the thread ends; the host device,
/// static, outlives them.
struct TargetViews {
    rtvs: ID3D12DescriptorHeap,
    dsvs: ID3D12DescriptorHeap,
}

thread_local! {
    static TARGET_VIEWS: std::cell::OnceCell<TargetViews> = const { std::cell::OnceCell::new() };
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    /// The host queues, by `crate::queues::GRAPHICS` and `COMPUTE`.
    queues: [ID3D12CommandQueue; 2],
    /// Each queue's fence, signalled behind what goes to it.
    fences: [ID3D12Fence; 2],
    /// The last value signalled on each queue's fence, behind the
    /// submission lock.
    submitted: Mutex<[u64; 2]>,
    /// The same values once their signals are on the queues, for threads
    /// that do not hold the submission lock (the relay's fetch).
    signalled: [std::sync::atomic::AtomicU64; 2],
    /// Per queue, the value of the other queue's fence it was told to wait
    /// for last ([`Host::order`]); held while a wait is put on a queue, so
    /// that what any thread sends after it is behind it.
    waited: Mutex<[u64; 2]>,
    /// Per host queue, the other queue's fence value the title's waits put
    /// its work behind, the highest so far ([`Host::title_ordered`]).
    ordered: [std::sync::atomic::AtomicU64; 2],
    /// A send of the layer's went to the graphics queue in the submission
    /// being prepared ([`Host::graphics_send`], [`Host::sends_signal`]).
    sends_made: std::sync::atomic::AtomicBool,
    /// The graphics queue's fence value signalled behind the layer's last
    /// sends ([`Host::sends_signal`]).
    sends_at: std::sync::atomic::AtomicU64,
    /// The copy queue: copies from upload memory into buffers in the
    /// card's memory, run beside the host queues ([`Host::copy_send`]); its
    /// fence, signalled behind each send.
    copy_queue: ID3D12CommandQueue,
    copy_fence: ID3D12Fence,
    /// The last value signalled on `copy_fence` (sent under the submission
    /// lock).
    copy_sent: std::sync::atomic::AtomicU64,
    /// Per host queue, the value of `copy_fence` it was told to wait for
    /// last, or found reached ([`Host::behind_copies`]).
    copy_waited: Mutex<[u64; 2]>,
    /// Signalled on the graphics queue behind each send that maps chunks
    /// of the pieces' buffers ([`Host::geometry_tiles_sent`]): the last
    /// value signalled, and the value the copy queue was told to wait for
    /// last ([`Host::copies_behind_tiles`]). Both under the submission lock.
    tiles_fence: ID3D12Fence,
    tiles_sent: std::sync::atomic::AtomicU64,
    tiles_waited: std::sync::atomic::AtomicU64,
    /// Waited on under the submission lock, for `fences[GRAPHICS]`.
    event: HANDLE,
    /// The size of a render target descriptor, for the slots of the
    /// threads' own view heaps ([`TargetViews`]; the depth heap has one).
    rtv_size: u32,
    /// With `LARP_D3D12_DEBUG` set: the debug layer's messages.
    messages: Option<ID3D12InfoQueue>,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<std::collections::BTreeMap<u64, Vec<Retired>>> =
    Mutex::new(std::collections::BTreeMap::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host submissions started so far, and the number up to which they have
/// finished: what is noted at the first is read by no list the card may
/// still run once the second has reached it.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// A list of ours sent ahead of a submission, open, and the lease of the
/// allocator it records from (`crate::allocators`).
type Small = (crate::allocators::Lease, ID3D12GraphicsCommandList);

/// The graphics queue's lists of the layer's sends ([`Host::small_list`]:
/// readback objects' bytes up to their copies, [`Host::small_send`]; the
/// texture events' uploads; title lists' waits
/// recorded anew), each with the submission it went in, the lease of the
/// allocator it was recorded from and the copies it names, held until that
/// submission has finished ([`FINISHED`]); then the lease goes back and the
/// list is used again.
type SmallList = (
    u64,
    Option<crate::allocators::Lease>,
    ID3D12GraphicsCommandList,
    Vec<std::sync::Arc<crate::shadow::Shadow>>,
);
static SMALL_LISTS: Mutex<Vec<SmallList>> = Mutex::new(Vec::new());

/// The copy queue's lists ([`Host::copy_send`]), each with the submission
/// it went ahead of and the lease of the allocator it was recorded from:
/// given back, and the list used again, once that submission has finished
/// ([`FINISHED`]), which its queue ran behind the list's copies.
type CopyList = (u64, Option<crate::allocators::Lease>, ID3D12GraphicsCommandList);
static COPY_LISTS: Mutex<Vec<CopyList>> = Mutex::new(Vec::new());

/// Keeps `small`, closed and sent ahead of submission `number`, with the
/// copies it names ([`SMALL_LISTS`]).
fn keep_small(number: u64, (lease, list): Small, held: Vec<std::sync::Arc<crate::shadow::Shadow>>) {
    lease.closed();
    SMALL_LISTS.lock().unwrap_or_else(|e| e.into_inner()).push((number, Some(lease), list, held));
}

/// Keeps `copy`, closed and sent ahead of submission `number` on the copy
/// queue ([`COPY_LISTS`]).
fn keep_copy(number: u64, (lease, list): Small) {
    lease.closed();
    COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner()).push((number, Some(lease), list));
}

/// Generic fail-closed state machine for coalescing multiple pre-submission
/// graphics-queue command recordings into one command list + single
/// `ExecuteCommandLists`.
///
/// `keep` and `run_post` execute **only** after `execute` succeeds (or, for
/// non-GPU post actions when no list was opened, when `self.list` is `None`).
/// If `execute` returns `Err` or the batch is dropped without flushing,
/// neither `keep` nor any post-execute action runs.
struct PreSubmitCore<L, H, P> {
    list: Option<L>,
    held: Vec<H>,
    post: Vec<P>,
}

impl<L, H, P> Default for PreSubmitCore<L, H, P> {
    fn default() -> Self {
        Self { list: None, held: Vec::new(), post: Vec::new() }
    }
}

impl<L, H, P> PreSubmitCore<L, H, P> {
    fn open_or_get(&mut self, open: impl FnOnce() -> L) -> &L {
        self.list.get_or_insert_with(open)
    }

    fn push_held(&mut self, item: H) {
        self.held.push(item);
    }

    fn push_post(&mut self, post: P) {
        self.post.push(post);
    }

    fn has_list(&self) -> bool {
        self.list.is_some()
    }

    fn flush<E>(
        self,
        execute: impl FnOnce(&L) -> Result<(), E>,
        keep: impl FnOnce(L, Vec<H>),
        mut run_post: impl FnMut(P),
    ) -> Result<bool, (E, L, Vec<H>, Vec<P>)> {
        let executed = if let Some(list) = self.list {
            if let Err(e) = execute(&list) {
                return Err((e, list, self.held, self.post));
            }
            keep(list, self.held);
            true
        } else {
            false
        };
        for post in self.post {
            run_post(post);
        }
        Ok(executed)
    }

    /// Extracts the recorded list, held resources, and deferred post-execute
    /// actions so the caller can fold the list into the main submission's
    /// `ExecuteCommandLists` slice. Returns `None` if no GPU list was opened.
    fn take_for_fold(self) -> Option<(L, Vec<H>, Vec<P>)> {
        self.list.map(|list| (list, self.held, self.post))
    }
}

/// Deferred post-execute notifications and retirements for [`PreSubmitBatch`].
/// Each variant holds all referenced upload/texture resources alive until the
/// coalesced `ExecuteCommandLists` completes, then runs its exact post-execute
/// side effects in FIFO order.
enum PreSubmitPost {
    ObjectUploads(Vec<crate::texevents::ObjectUpload>),
    Mips {
        seen: Vec<std::sync::Arc<crate::texevents::Hosted>>,
        shows: Vec<(u64, std::sync::Arc<crate::texevents::Hosted>)>,
        buffers: Vec<crate::texevents::UploadBuffer>,
    },
    TextureDrain {
        sent: Vec<std::sync::Arc<crate::texevents::Hosted>>,
        uploads: Vec<crate::texevents::Upload>,
        mirrors: Vec<u64>,
    },
    TextureFinish,
    ReadbackRelease {
        bytes: usize,
        buffers: Vec<ID3D12Resource>,
    },
    ReadbackRetire(Vec<ID3D12Resource>),
}

/// Stack-local coalescing batch for pre-submission graphics-queue sends inside
/// [`Host::submit`] (`LARP_OPT_PRE_BATCH`): lazily opens a single
/// [`Host::small_list`] on first use across `object_send`, `mips_send`,
/// `texture_drain`, and readback `small_and_heap_send`/`small_send`, then
/// closes and submits once via [`PreSubmitBatch::flush`].
#[derive(Default)]
struct PreSubmitBatch {
    core: PreSubmitCore<Small, std::sync::Arc<crate::shadow::Shadow>, PreSubmitPost>,
    has_tex_gpu: bool,
    has_readback_upload: bool,
}

impl PreSubmitBatch {
    fn open(&mut self, host: &Host, err_msg: &'static str) -> &ID3D12GraphicsCommandList {
        let (_, list) = self.core.open_or_get(|| {
            let Some(small) = host.small_list() else {
                fail(format_args!("{err_msg}"));
            };
            crate::cardzones::layer(&small.1, true, "layer: pre-submission sends");
            small
        });
        list
    }

    fn mark_tex_gpu(&mut self) {
        self.has_tex_gpu = true;
    }

    fn mark_readback_upload(&mut self) {
        self.has_readback_upload = true;
    }

    fn has_descriptor_post(&self) -> bool {
        self.core
            .post
            .iter()
            .any(|p| matches!(p, PreSubmitPost::Mips { .. } | PreSubmitPost::TextureDrain { .. } | PreSubmitPost::TextureFinish))
    }

    /// Returns `true` only when this batch has an open GPU command list that is
    /// safe to fold into index 0 of the main `GRAPHICS.ExecuteCommandLists`:
    /// - No descriptor-mutating post actions (`Mips`, `TextureDrain`,
    ///   `TextureFinish`), which must publish CPU descriptor-table updates
    ///   before title lists are enqueued.
    /// - No readback buffer uploads (`small_send` / `small_and_heap_send`),
    ///   which rely on the separate `ExecuteCommandLists` boundary and state
    ///   decay rather than an outgoing barrier.
    fn can_fold(&self) -> bool {
        self.core.has_list() && !self.has_readback_upload && !self.has_descriptor_post()
    }

    fn is_mips_drained(&self, hosted: &crate::texevents::Hosted) -> bool {
        let ptr = std::ptr::from_ref(hosted);
        self.core.post.iter().any(|p| match p {
            PreSubmitPost::Mips { seen, .. } => seen.iter().any(|h| std::ptr::eq(std::sync::Arc::as_ptr(h), ptr)),
            _ => false,
        })
    }

    fn push_held(&mut self, shadow: std::sync::Arc<crate::shadow::Shadow>) {
        self.core.push_held(shadow);
    }

    fn push_post(&mut self, post: PreSubmitPost) {
        self.core.push_post(post);
    }

    fn run_post(post: PreSubmitPost, number: u64, hitch_on: bool) {
        match post {
            PreSubmitPost::ObjectUploads(uploads) => {
                for u in uploads {
                    retire(u.buffer);
                    retire(u.host);
                }
            }
            PreSubmitPost::Mips { seen, shows, buffers } => {
                let _z = larp_tracy::zone!("pre_batch: post Mips");
                let t_tex = hitch_on.then(std::time::Instant::now);
                for h in &seen {
                    h.drained();
                }
                for (handle, hosted) in &shows {
                    hosted.set_sent(number);
                    crate::texevents::handle_sent(*handle, hosted);
                }
                if !shows.is_empty() {
                    let handles: Vec<u64> = shows.iter().map(|(h, _)| *h).collect();
                    crate::mips::sent_batch(&handles);
                }
                for buffer in buffers {
                    retire(buffer);
                }
                drop(seen);
                for (handle, _) in shows {
                    let slots = crate::texevents::slots_showing(handle);
                    crate::mips::remade(slots.len() as u64);
                    for slot in slots {
                        crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
                    }
                }
                if let Some(t) = t_tex {
                    present::hitch_add(present::HITCH_TEX_SEND, t.elapsed().as_micros() as u64);
                }
            }
            PreSubmitPost::TextureDrain { sent, uploads, mirrors } => {
                let _z = larp_tracy::zone!("pre_batch: post TextureDrain");
                let t_tex = hitch_on.then(std::time::Instant::now);
                for h in &sent {
                    h.set_sent(number);
                }
                for upload in uploads {
                    if let Some(buffer) = upload.buffer() {
                        retire(buffer);
                    }
                }
                for handle in mirrors {
                    crate::descriptor::mirror_now(handle);
                }
                if let Some(t) = t_tex {
                    present::hitch_add(present::HITCH_TEX_SEND, t.elapsed().as_micros() as u64);
                }
            }
            PreSubmitPost::TextureFinish => {
                let _z = larp_tracy::zone!("pre_batch: post TextureFinish");
                let t_tex = hitch_on.then(std::time::Instant::now);
                Host::texture_send_finish();
                if let Some(t) = t_tex {
                    present::hitch_add(present::HITCH_TEX_SEND, t.elapsed().as_micros() as u64);
                }
            }
            PreSubmitPost::ReadbackRelease { bytes, buffers } => {
                if !buffers.is_empty() {
                    retire_release(bytes, buffers);
                }
            }
            PreSubmitPost::ReadbackRetire(buffers) => {
                for buffer in buffers {
                    retire(buffer);
                }
            }
        }
    }

    /// Closes the recorded pre-submission graphics command list so it can be
    /// prepended to the main `GRAPHICS.ExecuteCommandLists` slice.
    fn close_for_fold(self, hitch_on: bool) -> Option<FoldedPreBatch> {
        let _zone = larp_tracy::zone!("submit: pre_batch_close");
        let has_tex_gpu = self.has_tex_gpu;
        let (small, held, post) = self.core.take_for_fold()?;
        let t_close = (hitch_on && has_tex_gpu).then(std::time::Instant::now);
        crate::cardzones::layer_close_folded(&small.1);
        // SAFETY: `small.1` is open on this thread's allocator; closing and
        // casting prepares it to execute at index 0 of the main submission's
        // `GRAPHICS.ExecuteCommandLists` slice while `held` and `post` keep
        // all referenced resources alive until `complete` retires them.
        let closed = unsafe {
            crate::submitzones::host(|| -> windows::core::Result<ID3D12CommandList> {
                small.1.Close()?;
                small.1.cast()
            })
        };
        if let Some(t) = t_close {
            present::hitch_add(present::HITCH_TEX_SEND, t.elapsed().as_micros() as u64);
        }
        match closed {
            Ok(cmd) => Some(FoldedPreBatch { cmd, small, held, post }),
            Err(e) => fail(format_args!("pre-submission graphics batch could not be closed ({e})")),
        }
    }

    fn flush(self, host: &Host, number: u64, hitch_on: bool) {
        let _zone = larp_tracy::zone!("submit: pre_batch_flush");
        let has_tex_gpu = self.has_tex_gpu;
        let res = self.core.flush(
            |(_, list)| {
                let t_exec = (hitch_on && has_tex_gpu).then(std::time::Instant::now);
                crate::cardzones::layer_close(list);
                let mut submitted_to_queue = false;
                // SAFETY: `list` is open on this thread's allocator; all
                // referenced textures, shadows, and upload buffers are kept
                // alive by `self.core.held` and `self.core.post` until after
                // `ExecuteCommandLists` succeeds and are then retired for
                // submission `number`.
                let exec = unsafe {
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        list.Close()?;
                        let cmd: ID3D12CommandList = list.cast()?;
                        host.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(cmd)]);
                        submitted_to_queue = true;
                        // `ExecuteCommandLists` returns `void`; check
                        // `GetDeviceRemovedReason()` immediately so observable
                        // queue rejection / device loss fails closed before
                        // publishing `drained` / `set_sent` / `handle_sent` / `remake`.
                        host.device.GetDeviceRemovedReason()?;
                        Ok(())
                    })
                };
                if let Some(t) = t_exec {
                    present::hitch_add(present::HITCH_TEX_SEND, t.elapsed().as_micros() as u64);
                }
                exec.map_err(|e| (e, submitted_to_queue))
            },
            |small, held| {
                host.card_sent(crate::queues::GRAPHICS);
                keep_small(number, small, held);
            },
            |post| Self::run_post(post, number, hitch_on),
        );
        if let Err(((e, submitted_to_queue), small, held, post)) = res {
            if submitted_to_queue {
                // Keep submitted command list, allocator lease, and referenced
                // upload/shadow payloads pinned during fatal device-loss teardown.
                std::mem::forget((small, held, post));
            }
            fail(format_args!("pre-submission graphics batch could not be sent ({e})"));
        }
    }
}

/// A closed [`PreSubmitBatch`] folded into index 0 of the main submission's
/// `GRAPHICS.ExecuteCommandLists` slice. Must either be completed via
/// [`Self::complete`] after `ExecuteCommandLists` + `GetDeviceRemovedReason()`
/// succeed, or pinned via [`Self::leak_on_device_loss`] if submission fails.
struct FoldedPreBatch {
    cmd: ID3D12CommandList,
    small: Small,
    held: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    post: Vec<PreSubmitPost>,
}

impl FoldedPreBatch {
    fn complete(self, number: u64, hitch_on: bool) {
        let _zone = larp_tracy::zone!("submit: pre_batch_post");
        let Self { cmd: _, small, held, post } = self;
        keep_small(number, small, held);
        for item in post {
            PreSubmitBatch::run_post(item, number, hitch_on);
        }
    }

    fn leak_on_device_loss(self) {
        std::mem::forget(self);
    }
}

/// Prepends `cmd` to `lists` at index 0 and shifts every group boundary in
/// `ends` by `+1` so bottom-of-pipe write fences stay aligned with their lists.
fn prepend_folded_list<T>(lists: &mut Vec<Option<T>>, ends: &mut [usize], cmd: T) {
    lists.insert(0, Some(cmd));
    for end in ends {
        *end += 1;
    }
}

/// Closes an unused pre-acquired [`Small`] list and returns it to `SMALL_LISTS`
/// at submission `0` (`<= FINISHED`) so the next `small_list()` immediately
/// reuses it without ever submitting it to the GPU.
fn return_unused_small((lease, list): Small) {
    // SAFETY: `list` is open on this thread's allocator with no commands recorded.
    if unsafe { list.Close() }.is_ok() {
        keep_small(0, (lease, list), Vec::new());
    }
}

/// Returns `true` if any key in `dirty` appears as either `(src, dst)` in
/// `copies`. Uses an 8-slot inline stack array for the common small-`dirty`
/// case (zero heap allocation) and spills to `FastSet` for larger inputs
/// (`O(N + M)`).
fn keys_overlap(
    dirty: impl ExactSizeIterator<Item = usize>,
    mut copies: impl Iterator<Item = (usize, usize)>,
) -> bool {
    const INLINE_CAP: usize = 8;
    let len = dirty.len();
    if len == 0 {
        return false;
    }
    if len <= INLINE_CAP {
        let mut inline = [0usize; INLINE_CAP];
        let mut count = 0usize;
        for k in dirty {
            inline[count] = k;
            count += 1;
        }
        let slice = &inline[..count];
        copies.any(|(src, dst)| slice.contains(&src) || slice.contains(&dst))
    } else {
        let mut set = FastSet::with_capacity_and_hasher(len, Default::default());
        set.extend(dirty);
        copies.any(|(src, dst)| set.contains(&src) || set.contains(&dst))
    }
}

/// Copies were sent to the copy queue ([`Host::copy_send`]) that its fence
/// is not yet signalled behind: signalled where the next host submission's
/// queue goes behind them ([`Host::behind_copies`]).
static COPIES_UNSIGNALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Since the last frame line: host submissions whose queue was to go behind
/// copies of the copy queue it was not behind yet ([`Host::behind_copies`]),
/// and of them those for which the copy queue had not reached them (a wait
/// was put on the queue).
static COPY_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line: per [`CopyClass`], the copies the copy queue
/// was sent and their bytes; then its lists (each an `ExecuteCommandLists`
/// call of its own) and its fence signals.
static COPY_COUNTS: [std::sync::atomic::AtomicU64; 2 * COPY_CLASSES + 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2 * COPY_CLASSES + 2];
const COPY_LIST_COUNT: usize = 2 * COPY_CLASSES;
const COPY_SIGNAL_COUNT: usize = 2 * COPY_CLASSES + 1;

/// What a copy on the copy queue carries (for the counts only).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum CopyClass {
    /// The fed graphics heap (`crate::heapfeed`).
    Heap = 0,
    /// A buffer object's bytes (`crate::bufobj`, `crate::shadow::owned_sends`).
    Object = 1,
    /// A taken buffer's bytes (`crate::wcheap`, `crate::shadow::owned_sends`).
    Taken = 2,
    /// Pieces' bytes (`crate::pieces`, [`Host::pieces_send`]).
    Pieces = 3,
}

/// How many [`CopyClass`]es there are.
const COPY_CLASSES: usize = 4;

/// A copy the copy queue makes ([`Host::copy_send`]): `len` bytes from
/// `offset` of upload buffer `from` to offset `at` of buffer `to` in the
/// card's memory.
pub(crate) struct CopyUp {
    pub(crate) class: CopyClass,
    pub(crate) to: ID3D12Resource,
    pub(crate) from: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

/// Disjoint ranges `[from, to)` of one buffer by their start, those that
/// touch joined.
/// Borrowed equivalent of [`CopyUp`] so callers can submit without cloning
/// `ID3D12Resource` COM pointers per copy.
pub(crate) struct CopyRef<'a> {
    pub(crate) class: CopyClass,
    pub(crate) to: &'a ID3D12Resource,
    pub(crate) from: &'a ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

#[derive(Default)]
struct Spans(std::collections::BTreeMap<u64, u64>);

impl Spans {
    /// Whether one range holds all of `[from, to)`.
    fn covers(&self, from: u64, to: u64) -> bool {
        self.0.range(..=from).next_back().is_some_and(|(_, &end)| end >= to)
    }

    /// Whether a range shares a byte with `[from, to)`.
    fn meets(&self, from: u64, to: u64) -> bool {
        self.0.range(..to).next_back().is_some_and(|(_, &end)| end > from)
    }

    fn add(&mut self, mut from: u64, mut to: u64, scratch: &mut Vec<u64>) {
        if let Some((&a, &b)) = self.0.range(..=from).next_back()
            && b >= from
        {
            from = a;
            to = to.max(b);
        }
        scratch.clear();
        scratch.extend(self.0.range(from..=to).map(|(&a, _)| a));
        for &a in scratch.iter() {
            if let Some(b) = self.0.remove(&a) {
                to = to.max(b);
            }
        }
        self.0.insert(from, to);
    }
}

/// The copies `copies` in the order they were taken, as the copy
/// queue's runs: indices into `copies`, in order. The same bytes are the
/// same offsets of the same buffer (the destinations are buffers of their
/// own: no two alias). A copy all of whose bytes later copies write is left
/// out (those hold later bytes); a copy that writes a byte an earlier copy
/// of the run writes begins the next run, which the queue runs after it.
fn copy_runs(copies: &[CopyRef<'_>]) -> Vec<Vec<usize>> {
    copy_runs_core(copies.len(), |i| {
        let c = &copies[i];
        (c.to.as_raw() as usize, c.at, c.len)
    })
}

#[derive(Default)]
struct GenSpans {
    gen_id: u32,
    spans: Spans,
}

// Adapted from CNF-Larp (72dadfb). Prove that each destination is written
// in ascending, disjoint spans. Different buffers may be interleaved.
// Bound the scan's per-item work and keep the existing planner for all
// other cases, including empty and overflowing spans.
fn ordered_copies(items: &[(usize, u64, u64, u32)]) -> bool {
    let mut ends = [(0usize, 0u64); 8];
    let mut used = 0;
    for &(id, at, end, _) in items {
        if end <= at || end == u64::MAX {
            return false;
        }
        if let Some((_, last)) = ends[..used].iter_mut().find(|(key, _)| *key == id) {
            if at < *last {
                return false;
            }
            *last = end;
        } else {
            if used == ends.len() {
                return false;
            }
            ends[used] = (id, end);
            used += 1;
        }
    }
    true
}

fn copy_runs_core(n: usize, get: impl Fn(usize) -> (usize, u64, u64)) -> Vec<Vec<usize>> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![vec![0]];
    }
    thread_local! {
        static COPY_RUNS_SCRATCH: std::cell::RefCell<(
            Vec<(usize, u64, u64, u32)>,
            Vec<u8>,
            Spans,
            FastMap<usize, GenSpans>,
            Vec<u64>,
            u32,
        )> = std::cell::RefCell::new((
            Vec::new(),
            Vec::new(),
            Spans::default(),
            FastMap::default(),
            Vec::new(),
            0,
        ));
    }
    COPY_RUNS_SCRATCH.with(|cell| {
        let (items, state, cluster_spans, run_map, scratch, gen_ctr) = &mut *cell.borrow_mut();
        items.clear();
        if items.capacity() < n {
            items.reserve(n - items.capacity());
        }
        let mut any_zero = false;
        for i in 0..n {
            let (to, at, len) = get(i);
            if len == 0 {
                any_zero = true;
            }
            items.push((to, at, at.saturating_add(len), i as u32));
        }
        if n >= 16 && ordered_copies(items) {
            return vec![(0..n).collect()];
        }
        // Sort by (buffer, start offset) so overlapping intervals on the same
        // buffer are contiguous connected components.
        items.sort_unstable_by_key(|&(to, at, _, _)| (to, at));

        // 0 = dropped (covered by later copies), 1 = kept & disjoint, 2 = kept & clustered.
        state.clear();
        state.resize(n, 1);
        let mut any_clustered = false;
        let mut kept_count = n;

        let mut start = 0usize;
        while start < n {
            let to = items[start].0;
            let mut max_end = items[start].2;
            let mut end = start + 1;
            while end < n && items[end].0 == to {
                let cur_at = items[end].1;
                if cur_at < max_end || (any_zero && cur_at <= max_end) {
                    if items[end].2 > max_end {
                        max_end = items[end].2;
                    }
                    end += 1;
                } else {
                    break;
                }
            }
            let clen = end - start;
            if clen == 1 {
                // Singleton: cannot be covered by or conflict with any other copy.
            } else if clen == 2 && !any_zero {
                let mut a = items[start];
                let mut b = items[start + 1];
                if a.3 > b.3 {
                    std::mem::swap(&mut a, &mut b);
                }
                // `a` is earlier than `b`.
                if b.1 <= a.1 && b.2 >= a.2 {
                    state[a.3 as usize] = 0;
                    kept_count -= 1;
                    // `b` is now alone in this component; stays `1` (disjoint).
                } else {
                    state[a.3 as usize] = 2;
                    state[b.3 as usize] = 2;
                    any_clustered = true;
                }
            } else {
                let cluster = &mut items[start..end];
                cluster.sort_unstable_by(|a, b| b.3.cmp(&a.3));
                cluster_spans.0.clear();
                let mut survivors = 0usize;
                let mut last_survivor = 0usize;
                for &(_, at, end_at, idx) in cluster.iter() {
                    if !cluster_spans.covers(at, end_at) {
                        cluster_spans.add(at, end_at, scratch);
                        survivors += 1;
                        last_survivor = idx as usize;
                    } else {
                        state[idx as usize] = 0;
                        kept_count -= 1;
                    }
                }
                if survivors >= 2 {
                    for &(_, _, _, idx) in cluster.iter() {
                        if state[idx as usize] != 0 {
                            state[idx as usize] = 2;
                        }
                    }
                    any_clustered = true;
                } else if survivors == 1 {
                    // Only one copy survived in this component: disjoint in pass 2.
                    state[last_survivor] = 1;
                }
            }
            start = end;
        }

        if kept_count == 0 {
            return Vec::new();
        }
        if !any_clustered {
            let mut only = Vec::with_capacity(kept_count);
            for (i, &st) in state.iter().enumerate() {
                if st != 0 {
                    only.push(i);
                }
            }
            return vec![only];
        }

        // General pass 2: only clustered copies (`state == 2`) touch `run_map`.
        // Generation tagging avoids freeing `BTreeMap`s on every run split.
        *gen_ctr = gen_ctr.wrapping_add(1);
        if *gen_ctr == 0 {
            run_map.clear();
            *gen_ctr = 1;
        }
        let mut cur_gen = *gen_ctr;
        let mut runs: Vec<Vec<usize>> = Vec::new();
        for i in 0..n {
            let st = state[i];
            if st == 0 {
                continue;
            }
            if st == 1 {
                if runs.is_empty() {
                    runs.push(Vec::new());
                }
                runs.last_mut().unwrap().push(i);
                continue;
            }
            let (to, at, len) = get(i);
            let end_at = at + len;
            let conflict = runs.is_empty()
                || run_map
                    .get(&to)
                    .is_some_and(|g| g.gen_id == cur_gen && g.spans.meets(at, end_at));
            if conflict {
                runs.push(Vec::new());
                *gen_ctr = gen_ctr.wrapping_add(1);
                if *gen_ctr == 0 {
                    run_map.clear();
                    *gen_ctr = 1;
                }
                cur_gen = *gen_ctr;
            }
            let entry = run_map.entry(to).or_default();
            if entry.gen_id != cur_gen {
                entry.spans.0.clear();
                entry.gen_id = cur_gen;
            }
            entry.spans.add(at, end_at, scratch);
            runs.last_mut().unwrap().push(i);
        }
        if run_map.capacity().saturating_mul(std::mem::size_of::<(usize, GenSpans)>()) > KEEP_BYTES {
            run_map.clear();
            run_map.shrink_to_fit();
        }
        runs
    })
}

#[cfg(test)]
mod copy_runs_tests {
    use super::*;

    fn copy_runs_ref(copies: &[(usize, u64, u64)]) -> Vec<Vec<usize>> {
        if copies.is_empty() {
            return Vec::new();
        }
        if copies.len() == 1 {
            return vec![vec![0]];
        }
        let mut later: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
        let mut kept = vec![false; copies.len()];
        let mut scratch = Vec::new();
        for (i, &(to, at, len)) in copies.iter().enumerate().rev() {
            let later = later.entry(to).or_default();
            if !later.covers(at, at + len) {
                kept[i] = true;
                later.add(at, at + len, &mut scratch);
            }
        }
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut run: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
        for (i, &(to, at, len)) in copies.iter().enumerate().filter(|(i, _)| kept[*i]) {
            if runs.is_empty() || run.get(&to).is_some_and(|s| s.meets(at, at + len)) {
                runs.push(Vec::new());
                run.clear();
            }
            run.entry(to).or_default().add(at, at + len, &mut scratch);
            if let Some(last) = runs.last_mut() {
                last.push(i);
            }
        }
        runs
    }

    #[test]
    fn ordered_copies_preserve_interleaved_destinations_and_reject_ambiguity() {
        let mut batch: Vec<_> = (0..128u64).map(|i| ((i % 8) as usize, i / 8 * 4, 4)).collect();
        let check = |batch: &[(usize, u64, u64)], ordered| {
            let items: Vec<_> = batch.iter().enumerate()
                .map(|(i, &(id, at, len))| (id, at, at.saturating_add(len), i as u32))
                .collect();
            assert_eq!(ordered_copies(&items), ordered);
            assert_eq!(copy_runs_core(batch.len(), |i| batch[i]), copy_runs_ref(batch));
        };
        check(&batch, true);
        for tail in [(0, 63, 4), (0, 0, 4), (8, 64, 4), (0, 64, 0)] {
            batch.push(tail);
            check(&batch, false);
            batch.pop();
        }
        assert!(!ordered_copies(&[(0, u64::MAX - 1, u64::MAX, 0)]));
    }

    #[test]
    fn copy_runs_matches_reference_fuzz() {
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let fixed: Vec<Vec<(usize, u64, u64)>> = vec![
            vec![],
            vec![(1, 0, 16)],
            vec![(1, 0, 20), (1, 0, 10), (1, 10, 10)],
            vec![(1, 5, 10), (1, 0, 10), (1, 10, 10)],
            vec![(1, 0, 10), (1, 10, 10), (1, 5, 10)],
            vec![(1, 5, 0), (1, 0, 5), (1, 5, 10)],
            vec![(1, 0, 5), (1, 5, 0), (1, 5, 10)],
            vec![(1, 0, 10), (2, 0, 10), (1, 0, 10), (3, 0, 10)],
        ];
        for case in &fixed {
            let expected = copy_runs_ref(case);
            let actual = copy_runs_core(case.len(), |i| case[i]);
            assert_eq!(actual, expected, "fixed case failed: {case:?}");
        }
        for _ in 0..2000 {
            let n = (next() % 40) as usize;
            let bufs = 1 + (next() % 5) as usize;
            let max_off = 1 + (next() % 64);
            let mut case = Vec::with_capacity(n);
            for _ in 0..n {
                let to = 1 + (next() as usize % bufs);
                let at = next() % max_off;
                let len = if next() % 20 == 0 { 0 } else { 1 + (next() % 16) };
                case.push((to, at, len));
            }
            let expected = copy_runs_ref(&case);
            let actual = copy_runs_core(case.len(), |i| case[i]);
            assert_eq!(actual, expected, "fuzz case failed: {case:?}");
        }
    }
}

/// Owned copy-queue batch sent to the dedicated FIFO `larp-copy` worker thread
/// when `LARP_OPT_ASYNC_COPY` is enabled.
struct CopyBatch {
    number: u64,
    copy_val: u64,
    tiles_wait: u64,
    pieces: Vec<CopyUp>,
    up: Vec<crate::shadow::OwnedSend>,
    heap: Option<(Vec<crate::heapfeed::Queued>, ID3D12Resource)>,
}

// SAFETY: D3D12 resources are free-threaded COM objects; the batch owns its
// references and is moved exclusively to the `larp-copy` worker thread.
unsafe impl Send for CopyBatch {}

enum CopyJob {
    Batch(CopyBatch),
    Drain(std::sync::mpsc::SyncSender<()>),
}

/// Number of batches queued on or being processed by `larp-copy`.
static COPY_WORKER_PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static COPY_WORKER_TX: OnceLock<Option<std::sync::mpsc::Sender<CopyJob>>> = OnceLock::new();

/// Lazily spawns the dedicated FIFO `larp-copy` worker thread at normal
/// priority. Returns `None` if thread creation fails (caller falls back to
/// synchronous submission).
fn copy_worker_tx() -> Option<&'static std::sync::mpsc::Sender<CopyJob>> {
    COPY_WORKER_TX
        .get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<CopyJob>();
            std::thread::Builder::new()
                .name("larp-copy".into())
                .spawn(move || {
                    larp_tracy::thread_name("larp-copy");
                    #[cfg(windows)]
                    unsafe {
                        use windows::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL,
                        };
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
                    }
                    while let Ok(job) = rx.recv() {
                        match job {
                            CopyJob::Batch(batch) => {
                                if let Some(host) = host() {
                                    host.run_copy_batch(batch);
                                }
                                COPY_WORKER_PENDING.fetch_sub(1, Ordering::Release);
                            }
                            CopyJob::Drain(done) => {
                                let _ = done.send(());
                            }
                        }
                    }
                })
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

/// Synchronously drains any in-flight `larp-copy` batches before the submit
/// thread touches `copy_queue` directly (e.g., after a live toggle of
/// `LARP_OPT_ASYNC_COPY` or `LARP_OPT_COPY_BATCH`). Fast-paths to a single
/// atomic load when `larp-copy` has no pending work.
fn drain_copy_worker() {
    if COPY_WORKER_PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    if let Some(Some(tx)) = COPY_WORKER_TX.get() {
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
        if tx.send(CopyJob::Drain(done_tx)).is_err() || done_rx.recv().is_err() {
            fail(format_args!("larp-copy worker exited unexpectedly while draining"));
        }
    }
}

/// The report's line of the copy queue, per frame: copies and
/// megabytes by [`CopyClass`], lists and fence signals, and the host
/// submissions put behind it ([`Host::behind_copies`]) with those it had
/// not reached. Said only when there is something to say.
pub(crate) fn copy_line(frames: f64) {
    let c: [u64; 2 * COPY_CLASSES + 2] = std::array::from_fn(|i| COPY_COUNTS[i].swap(0, Ordering::Relaxed));
    let waits = COPY_WAITS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if c.iter().all(|&v| v == 0) && waits == [0, 0] {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let class = |k: CopyClass| (n(c[2 * k as usize]), mb(c[2 * k as usize + 1]));
    let [h, o, t, w] = [CopyClass::Heap, CopyClass::Object, CopyClass::Taken, CopyClass::Pieces].map(class);
    tracing::debug!(
        "the copy queue per frame: copies sent (MB) of the fed graphics heap {:.1} ({:.2}), of buffer objects {:.1} \
         ({:.2}), of taken buffers {:.1} ({:.2}), of pieces {:.1} ({:.2}); {:.1} lists, {:.1} fence \
         signals; host submissions put behind it {:.1}, of them {:.1} it had not reached",
        h.0,
        h.1,
        o.0,
        o.1,
        t.0,
        t.1,
        w.0,
        w.1,
        n(c[COPY_LIST_COUNT]),
        n(c[COPY_SIGNAL_COUNT]),
        n(waits[0]),
        n(waits[1]),
    );
}

/// A retired object, dropped on whatever thread finishes the submission.
struct Retired(#[allow(dead_code)] Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] as it was last moved ([`tick`]): at every submission, at
/// every frame begun and every 100 ms by the thread that watches for stalls
/// (`crate::stall`). 0: not moved yet. A host object is noted as used at
/// every bind that names it (a run's profile: the clock was 4% of the
/// recording threads' samples), for an idle time of seconds.
static COARSE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Moves [`COARSE_MS`] to the clock (never back, whichever thread moves it
/// last).
pub(crate) fn tick() {
    COARSE_MS.fetch_max(now_ms(), Ordering::Relaxed);
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start, by [`COARSE_MS`] (the clock itself until that is
/// first moved). Host copies of title memory and host textures note when
/// they were last used with it.
pub(crate) fn moment() -> u64 {
    let ms = match COARSE_MS.load(Ordering::Relaxed) {
        0 => now_ms(),
        ms => ms,
    };
    (crate::frame::current() << 32) | ((ms / 100) & 0xffff_ffff)
}

/// A number no earlier call gave, never 0: what a container of the bind
/// path's takes each time it is emptied (a host list's [`HostList::id`] at
/// its reset), so that a note of the number says "this container, with
/// nothing emptied since", whichever list or state is pooled and used again.
pub(crate) fn fresh_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Notes in `used` that it was used at this [`moment`]: stored only where
/// that changes, so that threads binding the same object within a tenth of
/// a second read its line and leave it shared.
pub(crate) fn note_used(used: &std::sync::atomic::AtomicU64) {
    let now = moment();
    if used.load(Ordering::Relaxed) != now {
        used.store(now, Ordering::Relaxed);
    }
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (loose
/// shadows), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// The least free physical RAM, in MiB, for making new host copies
/// (`LARP_HOST_RAM_FLOOR_MB`, default 768; `0` turns the gate off).
/// Ported from Kelvaroq's 0091 host RAM floor: a run there died
/// `E_OUTOFMEMORY` with commit still showing 1,682 MB free but only
/// 147 MB of RAM resident — commit charge is not the resource that ran
/// out.
fn host_ram_floor_mb() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| host_ram_floor_from(std::env::var("LARP_HOST_RAM_FLOOR_MB").ok().as_deref()))
}

/// `LARP_HOST_RAM_FLOOR_MB`'s value: the megabyte count it parses to
/// (default 768, junk reads as the default).
fn host_ram_floor_from(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(768)
        .min(1 << 26)
}

/// Whether new host copies may be made with `avail` bytes of free
/// physical RAM: always when the floor is off or RAM could not be asked
/// (an unanswerable host counts as room, as in Kelvaroq's gate).
fn host_ram_ok_for(avail: Option<u64>, floor_mb: u64) -> bool {
    floor_mb == 0 || avail.map_or(true, |a| (a >> 20) >= floor_mb)
}

/// Whether a new host copy may be made now: [`host_ram_ok_for`] at the
/// run's floor and the RAM available at this moment. Consulted only
/// where a copy is *optional* (a card-side shadow copy): paths that
/// return host memory (uploads) are never gated on it.
pub(crate) fn host_ram_ok() -> bool {
    let floor = host_ram_floor_mb();
    if floor == 0 {
        return true;
    }
    host_ram_ok_for(available_physical_ram(), floor)
}

#[cfg(test)]
mod host_ram_floor_tests {
    use super::*;

    #[test]
    fn the_ram_floor_is_a_megabyte_count_with_a_sane_default() {
        assert_eq!(host_ram_floor_from(None), 768);
        assert_eq!(host_ram_floor_from(Some("512")), 512);
        assert_eq!(host_ram_floor_from(Some(" 0 ")), 0);
        assert_eq!(host_ram_floor_from(Some("soon")), 768);
    }

    #[test]
    fn the_measured_death_state_is_not_room() {
        // 147 MiB resident free with a 768 MiB floor: no new host copies.
        assert!(!host_ram_ok_for(Some(147 << 20), 768));
        assert!(host_ram_ok_for(Some(768 << 20), 768));
        assert!(!host_ram_ok_for(Some((768 << 20) - (1 << 20)), 768));
    }

    #[test]
    fn unknown_ram_and_a_zero_floor_count_as_room() {
        assert!(host_ram_ok_for(None, 768));
        assert!(host_ram_ok_for(Some(0), 0));
        assert!(host_ram_ok_for(None, 0));
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory).
fn sweep() {
    tick();
    // Staged views, every few frames (`crate::descriptor::stage`).
    crate::descriptor::stage::sweep();
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::save_lists_soon();
    crate::shadow::let_go_idle();
}

/// The number of the last submission finished (waited for, or landed).
pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// The number of the last submission started.
pub(crate) fn started() -> u64 {
    STARTED.load(Ordering::Acquire)
}

/// `LARP_NOTE_BUFFERS=1`: whether host objects of 1 MiB or more are
/// logged as they are made and as they go ([`note_buffer`], [`note_texture`]).
fn notes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_NOTE_BUFFERS").is_some_and(|v| v == "1"))
}

/// `LARP_NOTE_BUFFERS=1`: a log line for each host buffer of 1 MiB or
/// more as it is made (what it is for, its size, its address on the card),
/// and one as the host destroys it ([`Gone`]), to name the objects whose
/// memory a fault report's address lay in: the report lists every range
/// that ever held the address, with the times it was bound and unbound.
pub(crate) fn note_buffer(what: &'static str, buffer: &ID3D12Resource, size: u64) {
    if size < (1 << 20) || !notes_on() {
        return;
    }
    // SAFETY: a plain query of a buffer.
    let at = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(what, size, at = format_args!("{at:#x}"), "noted host objects: a buffer made");
    Gone::attach(buffer, what, format!("size={size} at={at:#x}"));
}

/// `LARP_NOTE_BUFFERS=1`: as [`note_buffer`], for a host texture of 1 MiB
/// or more (by the host's allocation size). D3D12 gives a texture no address
/// on the card: the fault report names its range by the image's size, levels
/// and format, so its line gives those.
pub(crate) fn note_texture(what: &'static str, texture: &ID3D12Resource) {
    if !notes_on() {
        return;
    }
    let Some(host) = host() else { return };
    // SAFETY: plain queries of a live texture and the device.
    let (desc, size) = unsafe {
        let desc = texture.GetDesc();
        (desc, host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes)
    };
    if size < (1 << 20) {
        return;
    }
    let shape = format!(
        "size={size} {}x{}x{} levels={} format={} flags={:#x}",
        desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format.0, desc.Flags.0
    );
    tracing::debug!(what, "noted host objects: a texture made, {shape}");
    Gone::attach(texture, what, shape);
}

/// What a noted host object was, logged when the host destroys the object:
/// kept as private data of the object, which the host releases when it
/// destroys it, after it gave back the object's memory (vkd3d-proton
/// `d3d12_resource_destroy`, as D3D12 does). A minimal COM object: its first
/// field is the table of `IUnknown`'s three methods.
#[repr(C)]
struct Gone {
    methods: &'static GoneMethods,
    refs: AtomicU32,
    what: &'static str,
    shape: String,
    /// The object, as [`LET_GO`] has it.
    #[cfg(feature = "diagnostics")]
    object: usize,
}

#[repr(C)]
struct GoneMethods {
    query: unsafe extern "system" fn(*mut std::ffi::c_void, *const windows::core::GUID, *mut *mut std::ffi::c_void) -> windows::core::HRESULT,
    add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
}

/// The key of [`Gone`] in an object's private data.
const GONE_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f14);

static GONE_METHODS: GoneMethods = GoneMethods { query: Gone::query, add_ref: Gone::add_ref, release: Gone::release };

impl Gone {
    /// Gives `object` a [`Gone`] that logs `what` and `shape` when the host
    /// destroys it.
    fn attach(object: &ID3D12Resource, what: &'static str, shape: String) {
        Gone::attach_as(object, &GONE_KEY, what, shape);
    }

    /// [`Gone::attach`] under `key`: an object has one `Gone` for each key.
    fn attach_as(object: &ID3D12Resource, key: &windows::core::GUID, what: &'static str, shape: String) {
        let gone = Box::into_raw(Box::new(Gone {
            methods: &GONE_METHODS,
            refs: AtomicU32::new(1),
            what,
            shape,
            #[cfg(feature = "diagnostics")]
            object: object.as_raw() as usize,
        }));
        // SAFETY: a COM object of ours, its first field its method table;
        // the `IUnknown` made here owns the reference it was made with.
        let unknown = unsafe { windows::core::IUnknown::from_raw(gone.cast()) };
        // SAFETY: a plain call on a live object; the host takes a reference
        // of its own.
        if let Err(e) = unsafe { object.SetPrivateDataInterface(key, &unknown) } {
            tracing::warn!(error = %e, what, "noted host objects: one takes no private data; its end is not said");
        }
    }

    unsafe extern "system" fn query(
        this: *mut std::ffi::c_void,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller passes an interface id and a place for the answer.
        unsafe {
            if !iid.is_null() && *iid == windows::core::IUnknown::IID {
                Gone::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        unsafe { &*this.cast::<Gone>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        let left = unsafe { &*this.cast::<Gone>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `attach`.
            let gone = unsafe { Box::from_raw(this.cast::<Gone>()) };
            #[cfg(feature = "diagnostics")]
            if gone.what == crate::shows::WHAT {
                crate::shows::gone(gone.object, &gone.shape);
                return left;
            }
            tracing::debug!(what = gone.what, "noted host objects: one gone, {}", gone.shape);
            #[cfg(feature = "diagnostics")]
            if gone.what == LET_GO_WHAT {
                let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(map) = let_go.as_mut() {
                    map.remove(&gone.object);
                    LET_GO_N.store(map.len(), Ordering::Relaxed);
                }
            }
        }
        left
    }
}

/// The key of `crate::shows`'s [`Gone`] in an object's private data.
#[cfg(feature = "diagnostics")]
const SHOWN_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f16);

/// Diagnostics (`crate::shows`): `object`, written into a descriptor for
/// the first time, tells that record its end, with `shape`.
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_shown(object: &ID3D12Resource, shape: String) {
    Gone::attach_as(object, &SHOWN_KEY, crate::shows::WHAT, shape);
}

/// Diagnostics: the host textures a freed slot's host slot showed when it
/// was made null with the slot still held back from the title's pool
/// (`crate::descriptor::host`, `HostHeap::make_from`; `crate::slotfree`),
/// by the object's address with what was said of it, from that null until
/// the host destroys the texture ([`Gone`] under [`LET_GO_KEY`]). A card
/// fault's dump has named destroyed textures of the sizes such nulls let
/// go, read by a program half a minute after: the lines say whether the
/// null is what ends the texture (who else holds it then), when the host
/// destroys it, and whether a slot is made of it again in between
/// ([`shown_after_let_go`]); named objects carry the null in their name,
/// so a dump says whether its texture is one of these.
#[cfg(feature = "diagnostics")]
static LET_GO: Mutex<Option<FastMap<usize, String>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
static LET_GO_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
const LET_GO_WHAT: &str = "a texture let go at a held slot's null";
/// The key of [`LET_GO`]'s [`Gone`] in a texture's private data.
#[cfg(feature = "diagnostics")]
const LET_GO_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f15);

/// Diagnostics ([`LET_GO`]): the host slot `slot` of the title slot at
/// `handle` is made null while the title's pool has not the slot back, and
/// lets go of `texture`, which it showed (the caller holds `texture` by a
/// reference of its own beside the slot's). `others`: the other slots of
/// the heap that keep the texture, how many and the first of them; asked
/// only when something beside the slot holds it, and at most
/// [`LET_GO_LOOKS`] times a frame (it walks the heap's slots).
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go_at_null(texture: &ID3D12Resource, slot: u32, handle: u64, showed: &str, others: impl FnOnce() -> (usize, Vec<u32>)) {
    /// The walks of the heap a frame, and the lines since the start.
    const LET_GO_LOOKS: u64 = 8;
    const LET_GO_SAID: u64 = 4000;
    static LOOKS: Mutex<(u64, u64)> = Mutex::new((u64::MAX, 0));
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let raw = texture.as_raw() as usize;
    let frame = crate::frame::current();
    // (The slot's reference and the caller's.)
    let beside = references(texture).saturating_sub(2);
    // SAFETY: a plain query of a live texture.
    let d = unsafe { texture.GetDesc() };
    let shape = format!(
        "{}x{}x{} levels={} format={} flags={:#x}",
        d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0
    );
    let slots = if beside == 0 {
        "none looked for".to_string()
    } else {
        let look = {
            let mut looks = LOOKS.lock().unwrap_or_else(|e| e.into_inner());
            if looks.0 != frame {
                *looks = (frame, 0);
            }
            looks.1 += 1;
            looks.1 <= LET_GO_LOOKS
        };
        if look {
            let (n, first) = others();
            format!("{n} {first:?}")
        } else {
            "not looked for (the frame's walks are spent)".to_string()
        }
    };
    let said = format!(
        "slot {slot} at {handle:#x}, frame {frame}, {shape}, object {raw:#x}; it showed {showed}; references beside the slot's {beside} (other slots of the heap, lists, staged views, the texture's owner); other slots that keep it: {slots}"
    );
    let first = {
        let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
        let map = let_go.get_or_insert_with(Default::default);
        let first = map.insert(raw, said.clone()).is_none();
        LET_GO_N.store(map.len(), Ordering::Relaxed);
        first
    };
    if SAID.fetch_add(1, Ordering::Relaxed) < LET_GO_SAID {
        tracing::trace!("freed view slots: a held slot's null lets go of a host texture{}: {said}", if first { "" } else { " (let go by another such null before)" });
    }
    if first {
        name(texture, || format!("let go at null: slot {slot} frame {frame} {shape}"));
        Gone::attach_as(texture, &LET_GO_KEY, LET_GO_WHAT, said);
    }
}

/// Diagnostics ([`LET_GO`]): host slot `slot` is made of `texture`; said
/// if a held slot's null let go of that texture and the host has not
/// destroyed it since.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_after_let_go(texture: &ID3D12Resource, slot: u32, by: &str) {
    if LET_GO_N.load(Ordering::Relaxed) == 0 {
        return;
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(said) = let_go.as_ref().and_then(|map| map.get(&(texture.as_raw() as usize)))
        && SAID.fetch_add(1, Ordering::Relaxed) < 400
    {
        tracing::debug!(
            "freed view slots: slot {slot} is made ({by}) of a host texture a held slot's null let go of (frame {}): {said}",
            crate::frame::current()
        );
    }
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    let started = STARTED.load(Ordering::Acquire);
    if started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(started)
        .or_default()
        .push(Retired(Box::new(object)));
}

/// Bounded background reaper for release-only GPU objects (upload buffers,
/// shadow Arcs, deferred COM refs) whose `Drop` performs only COM `Release()` /
/// memory free — never completion side effects such as `rt::Remake`.
type ReleaseEntry = (u64, usize, Box<dyn std::any::Any + Send>);
static RETIRED_RELEASE: Mutex<std::collections::BTreeMap<u64, Vec<ReleaseEntry>>> =
    Mutex::new(std::collections::BTreeMap::new());
/// Approximate upload bytes currently queued in `larp-reaper`; batches that
/// would push retained memory over `REAPER_BYTE_BUDGET` drop inline instead.
static REAPER_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const REAPER_BYTE_BUDGET: usize = 64 * 1024 * 1024;

pub(crate) fn retire_release<T: Send + 'static>(bytes: usize, object: T) {
    let started = STARTED.load(Ordering::Acquire);
    retire_release_at(started, bytes, object);
}

pub(crate) fn retire_release_at<T: Send + 'static>(submission: u64, bytes: usize, object: T) {
    if submission <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
    // Recheck under lock so a concurrent `bury()` cannot miss this entry.
    if submission <= FINISHED.load(Ordering::Acquire) {
        drop(retired);
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    retired.entry(submission).or_default().push((submission, bytes, Box::new(object)));
}

enum ReapItem {
    One(usize, Box<dyn std::any::Any + Send>),
    Batch(usize, Vec<ReleaseEntry>),
}

/// Bounded background reaper channel so heavy COM `Release()` drops of completed
/// uploads/shadows do not stall `larp-relay`, `larp-land`, or `Host::submit`.
fn reaper_tx() -> Option<&'static std::sync::mpsc::SyncSender<ReapItem>> {
    static TX: OnceLock<Option<std::sync::mpsc::SyncSender<ReapItem>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<ReapItem>(64);
        std::thread::Builder::new()
            .name("larp-reaper".into())
            .spawn(move || {
                background_thread();
                while let Ok(job) = rx.recv() {
                    match job {
                        ReapItem::One(bytes, item) => {
                            drop(item);
                            if bytes != 0 {
                                REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                            }
                        }
                        ReapItem::Batch(bytes, batch) => {
                            if crate::perf_flags::opt_tex_pool() && batch.len() > 16 {
                                for (i, item) in batch.into_iter().enumerate() {
                                    drop(item);
                                    if (i & 15) == 15 {
                                        std::thread::yield_now();
                                    }
                                }
                            } else {
                                drop(batch);
                            }
                            if bytes != 0 {
                                REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                            }
                        }
                    }
                }
            })
            .ok()
            .map(|_| tx)
    })
    .as_ref()
}

/// Drops `object` on the bounded background `larp-reaper` thread if available
/// and within `REAPER_BYTE_BUDGET`, otherwise drops it inline.
pub(crate) fn reap<T: Send + 'static>(bytes: usize, object: T) {
    if bytes <= REAPER_BYTE_BUDGET
        && let Some(tx) = reaper_tx()
    {
        let prev = REAPER_BYTES.fetch_add(bytes, Ordering::Relaxed);
        if prev.saturating_add(bytes) <= REAPER_BYTE_BUDGET {
            if let Err(
                std::sync::mpsc::TrySendError::Full(item)
                | std::sync::mpsc::TrySendError::Disconnected(item),
            ) = tx.try_send(ReapItem::One(bytes, Box::new(object)))
            {
                if bytes != 0 {
                    REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                }
                drop(item);
            }
            return;
        }
        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
    }
    drop(object);
}

/// Drops what waited for submissions up to `finished`.
/// `RETIRED` (which may hold completion actions like `rt::Remake`) is always
/// dropped synchronously before returning; `RETIRED_RELEASE` (release-only COM
/// uploads/shadows) is handed to the bounded `larp-reaper` worker when enabled
/// and within `REAPER_BYTE_BUDGET`, falling back to inline drop otherwise.
fn bury(finished: u64) {
    let done = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            std::collections::BTreeMap::new()
        } else {
            let keep = retired.split_off(&(finished.saturating_add(1)));
            std::mem::replace(&mut *retired, keep)
        }
    };
    drop(done);
    let release_done: Vec<ReleaseEntry> = {
        let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let keep = retired.split_off(&(finished.saturating_add(1)));
        let ready = std::mem::replace(&mut *retired, keep);
        ready.into_values().flatten().collect()
    };
    if release_done.is_empty() {
        return;
    }
    let batch_bytes = release_done
        .iter()
        .fold(0usize, |acc, (_, b, _)| acc.saturating_add(*b));
    if crate::perf_flags::opt_release_held()
        && batch_bytes <= REAPER_BYTE_BUDGET
        && let Some(tx) = reaper_tx()
    {
        let prev = REAPER_BYTES.fetch_add(batch_bytes, Ordering::Relaxed);
        if prev.saturating_add(batch_bytes) <= REAPER_BYTE_BUDGET {
            if let Err(
                std::sync::mpsc::TrySendError::Full(item)
                | std::sync::mpsc::TrySendError::Disconnected(item),
            ) = tx.try_send(ReapItem::Batch(batch_bytes, release_done))
            {
                if batch_bytes != 0 {
                    REAPER_BYTES.fetch_sub(batch_bytes, Ordering::Relaxed);
                }
                drop(item);
            }
            return;
        }
        REAPER_BYTES.fetch_sub(batch_bytes, Ordering::Relaxed);
    }
    drop(release_done);
}

/// Immediately offloads an already-settled release-only object to `larp-reaper`
/// when `LARP_OPT_RELEASE_HELD` is active and within budget; else drops inline.
pub(crate) fn reap_now<T: Send + 'static>(bytes: usize, object: T) {
    if crate::perf_flags::opt_release_held() {
        reap(bytes, object);
    } else {
        drop(object);
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline creations and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses, in three runs, each came within 5 ms of a
/// pipeline creation that no line of the log tied to them.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]).
pub(crate) fn trail(what: impl FnOnce() -> String) {
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What the submitting thread is doing now and for how long (the stall
/// observer's report, `crate::stall::say`).
pub(crate) fn submitting_now() -> String {
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    format!(
        "the submitting thread is {phase} (of {} lists) for {:.1} ms",
        SUBMITTING[1].load(Ordering::Relaxed),
        now_us().saturating_sub(SUBMITTING[2].load(Ordering::Relaxed)) as f64 / 1000.0
    )
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline creations running,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = SUBMITTING[0].load(Ordering::Relaxed);
    // Submissions sent ahead ([`late`]) run on the card whatever the
    // submitting thread is doing.
    let open = STARTED.load(Ordering::Relaxed).saturating_sub(FINISHED.load(Ordering::Relaxed));
    let card = match (phase, open) {
        (2, _) => String::new(),
        (_, 0) => " (nothing of ours was running on the card)".to_owned(),
        (_, n) => format!(" ({n} submissions started and not finished)"),
    };
    let phase = match phase {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    let mut text = format!(
        "the submitting thread was {phase}{card}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed. Then the flights still in the line, with their
/// lists' pipelines (those the relay took out of it to land are said
/// where it finds the removal, [`Host::relay_land`]); not waited for if
/// another thread holds the line.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("device removal: {}", removal_context());
    let line = match LINE.try_lock() {
        Ok(line) => line,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            tracing::error!("device removal: the line of flights sent ahead was held by another thread; its flights are not said");
            return;
        }
    };
    let flights = flights_of(&line);
    if !flights.is_empty() {
        say_flights(&flights, "in the line at the removal", 0, true);
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued on either
/// host queue; how much of that while the thread that holds the submission
/// lock was working (the card idle behind us: preparing and copying back
/// are done with the card standing); how long that thread stood waiting for
/// the card; how long both host queues had something of ours to run with
/// neither standing at a wait for the other (the card could run both); and
/// per queue how long it stood at a wait for the other ([`card_clock_held`]).
///
/// Every send of lists to a queue is followed by a signal on a fence of the
/// clock's own for that queue ([`Host::card_sent`]). A thread of the clock
/// per queue waits for the newest signal on it and notes the moment the
/// card reached it with nothing newer sent; the next send to that queue
/// ends that queue's idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    /// A fence per host queue.
    fences: [ID3D12Fence; 2],
    /// The host's own fence per host queue ([`Host::fences`]), which a
    /// queue's wait for the other names.
    host: [ID3D12Fence; 2],
    state: Mutex<ClockState>,
    /// Per queue: a signal was sent.
    sent: [std::sync::Condvar; 2],
    /// Per queue: a wait for the other queue was put on it.
    waits: [std::sync::Condvar; 2],
}

/// [`CardClock`]'s state.
struct ClockState {
    /// Signals sent so far on each queue's fence.
    sent: [u64; 2],
    /// Per queue, since when the card has reached its last signal (`None`
    /// while something sent to it is not run).
    idle: [Option<std::time::Instant>; 2],
    /// While both are idle: since when, and what [`worked`] said then.
    none: Option<(std::time::Instant, u64)>,
    /// Per queue, the waits for the other queue put on it and not yet
    /// watched, oldest first: the signals sent on its fence before the
    /// wait, and the value of the other queue's host fence it waits for.
    waits: [std::collections::VecDeque<(u64, u64)>; 2],
    /// Per queue, while it stands at a wait for the other queue (what was
    /// sent to it before the wait has run, the other has not reached the
    /// wait's value): since when.
    held: [Option<std::time::Instant>; 2],
    /// While both have something sent and not run and neither stands at a
    /// wait for the other: since when.
    both: Option<std::time::Instant>,
}

/// After a change of a queue's idle or held time: starts or ends the
/// stretch in which both queues run something ([`ClockState::both`]).
fn clock_both(state: &mut ClockState) {
    let on = (0..2).all(|q| state.idle[q].is_none() && state.held[q].is_none());
    if on {
        state.both.get_or_insert_with(std::time::Instant::now);
    } else if let Some(since) = state.both.take() {
        CARD_CLOCK_US[3].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// The clock's second thread for host queue `queue`: for each wait for the
/// other queue put on it, in order, notes from when the queue stands at
/// the wait (what was sent before it has run) until the other queue has
/// reached the wait's value.
fn card_clock_held(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let reached = |fence: &ID3D12Fence, value: u64| {
        // SAFETY: a plain query; the fence and this thread's event.
        unsafe {
            if fence.GetCompletedValue() < value && fence.SetEventOnCompletion(value, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
    };
    let other = crate::queues::other(queue);
    loop {
        let (before, value) = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            loop {
                if let Some(wait) = state.waits[queue].pop_front() {
                    break wait;
                }
                state = clock.waits[queue].wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        reached(&clock.fences[queue], before);
        // SAFETY: a plain query.
        if unsafe { clock.host[other].GetCompletedValue() } >= value {
            continue;
        }
        {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            state.held[queue] = Some(std::time::Instant::now());
            clock_both(&mut state);
        }
        reached(&clock.host[other], value);
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(since) = state.held[queue].take() {
            CARD_CLOCK_US[4 + queue].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        clock_both(&mut state);
    }
}

// SAFETY: fences (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread for host queue `queue`: waits for the newest signal
/// sent to it and notes when the card got there with nothing newer behind
/// it.
fn card_clock_watch(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let other = crate::queues::other(queue);
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            while state.sent[queue] == seen {
                state = clock.sent[queue].wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.sent[queue]
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fences[queue].SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.sent[queue] == target && state.idle[queue].is_none() {
            let now = std::time::Instant::now();
            state.idle[queue] = Some(now);
            clock_both(&mut state);
            if state.idle[other].is_some() {
                state.none = Some((now, worked()));
            }
        }
    }
}

/// Presents sent ahead ([`late`]), since the last frame-rate line: how many
/// earlier ones the card had not finished at each, how long the swap
/// chain's `Present` took, and how long after that call the present's own
/// flight landed (the card had copied the frame to the back buffer). For
/// the question of how far the title's frames run ahead of the picture.
#[derive(Default)]
struct PresentsAhead {
    /// Presents in the air by the submission they flew as, and when their
    /// `Present` returned.
    flying: std::collections::VecDeque<(u64, std::time::Instant)>,
    presents: u64,
    /// Earlier presents in the air at a present: summed, the most.
    air: (u64, u64),
    /// `Present` calls, microseconds: summed, the longest.
    call: (u64, u64),
    /// From `Present` returning to the flight landing, microseconds:
    /// landings, summed, the longest.
    land: (u64, u64, u64),
}

static PRESENTS_AHEAD: Mutex<Option<PresentsAhead>> = Mutex::new(None);

fn presents_ahead() -> std::sync::MutexGuard<'static, Option<PresentsAhead>> {
    PRESENTS_AHEAD.lock().unwrap_or_else(|e| e.into_inner())
}

/// A present sent ahead as submission `flown`, with `air` earlier ones not
/// finished, whose `Present` took `call`.
fn present_ahead(flown: u64, air: u64, call: std::time::Duration) {
    let mut p = presents_ahead();
    let p = p.get_or_insert_with(PresentsAhead::default);
    let us = call.as_micros() as u64;
    p.presents += 1;
    p.air = (p.air.0 + air, p.air.1.max(air));
    p.call = (p.call.0 + us, p.call.1.max(us));
    p.flying.push_back((flown, std::time::Instant::now()));
}

/// Submissions up to `last` have landed: the presents among them.
fn presents_landed(last: u64) {
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    while let Some(&(flown, since)) = p.flying.front() {
        if flown > last {
            break;
        }
        p.flying.pop_front();
        let us = since.elapsed().as_micros() as u64;
        p.land = (p.land.0 + 1, p.land.1 + us, p.land.2.max(us));
    }
}

/// For the frame-rate line: [`PresentsAhead`].
fn presents_ahead_line() {
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    if p.presents == 0 {
        return;
    }
    let n = p.presents as f64;
    tracing::debug!(
        "presents sent ahead: {} since the last line; earlier presents the card had not finished at each: {:.2} on \
         average, {} at most; the swap chain's Present call {:.2} ms on average, {:.1} ms the longest; from that call \
         to the present's flight landing {:.1} ms on average, {:.1} ms the longest ({} landed)",
        p.presents,
        p.air.0 as f64 / n,
        p.air.1,
        p.call.0 as f64 / n / 1000.0,
        p.call.1 as f64 / 1000.0,
        if p.land.0 == 0 { 0.0 } else { p.land.1 as f64 / p.land.0 as f64 / 1000.0 },
        p.land.2 as f64 / 1000.0,
        p.land.0,
    );
    (p.presents, p.air, p.call, p.land) = (0, (0, 0), (0, 0), (0, 0, 0));
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time. Returns the card's busy share by this count, in percent.
fn card_clock_line(frames: f64, ms: f64) -> f64 {
    let [idle, behind, stood, both, graphics, compute] =
        CARD_CLOCK_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    let busy = if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 };
    tracing::debug!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms; both host queues had \
         something of ours to run, neither standing at a wait for the other, {both:.1} ms; standing at a wait for \
         the other queue: the graphics queue {graphics:.1} ms, the compute queue {compute:.1} ms",
        busy
    );
    busy
}

/// Of the preparing: title memory copies (microseconds, bytes), since the
/// last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of one run,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second list, for its prelude or its list
/// behind, made when it first needs one, [`HostList::prelude`]); and, in
/// diagnostics builds, the bytes the process's private memory grew by while
/// lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in one run, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in one run: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (around the making of lists).
#[cfg(feature = "diagnostics")]
pub(crate) fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// The process's private memory that is in the PC's physical memory (the
/// performance panel's RAM row). The private bytes are not that on
/// Windows: they count every page committed, touched or not, and whatever
/// else the system charges to the process's commit. Windows reports the
/// private working set in the longer form of the counters
/// (`PROCESS_MEMORY_COUNTERS_EX2`, Windows 10 22H2 on); a system that
/// fills only the short form leaves the field 0, or refuses the longer
/// one, and the private bytes stand in: an older Windows, and Wine, whose
/// private bytes are the anonymous memory resident or swapped out, so the
/// same thing already.
pub(crate) fn private_resident() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    /// `PROCESS_MEMORY_COUNTERS_EX2`: `cb`, the page faults, six sizes
    /// (the working set's and the quotas'), `PagefileUsage`, its peak and
    /// `PrivateUsage`, `PrivateWorkingSetSize`, `SharedCommitUsage`.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        _page_faults: u32,
        _before: [usize; 6],
        pagefile: usize,
        _between: [usize; 2],
        private_working_set: usize,
        _shared_commit: u64,
    }
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    // SAFETY: our own process; the structure begins as the short form does
    // and `cb` says its whole size, which is what the call may fill.
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) } != 0;
    if filled && c.private_working_set != 0 {
        return c.private_working_set as u64;
    }
    // The short form, which every system fills.
    c = Counters { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: as above; the short form is the structure's beginning, up
    // to the peak of `PagefileUsage`.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
    c.pagefile as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// What the runtime prints with the diagnostics report, after the GPU side's
/// lines (`larp-hle`: the storage module's counts, the settings
/// manager's update), in the order they were added.
static ON_REPORT: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// Adds to what the runtime prints with each diagnostics report.
pub fn on_report(report: fn()) {
    ON_REPORT.lock().unwrap_or_else(|e| e.into_inner()).push(report);
}

/// What the runtime prints with each report in every build, release too
/// (`larp-hle` gameinput's line).
static ON_EVERY_REPORT: OnceLock<fn()> = OnceLock::new();

/// Sets what the runtime prints with each report, in every build.
pub fn on_every_report(report: fn()) {
    let _ = ON_EVERY_REPORT.set(report);
}

/// What each of the layer's threads that does a frame's work beside the
/// title's threads calls first (`larp-hle`'s placement: binds it where
/// the title's threads run).
static ON_FRAME_THREAD: OnceLock<fn()> = OnceLock::new();

/// Sets what each of the layer's frame threads calls first.
pub fn on_frame_thread(start: fn()) {
    let _ = ON_FRAME_THREAD.set(start);
}

/// Called first by each of the layer's frame threads: the relay, its
/// helper and the lander, the memory value watcher, the shadow refresh
/// workers, the texture thread, the frame pacer. The layer's other
/// threads (pipeline compiles, writers, watchers, the window) do not call
/// it.
pub(crate) fn frame_thread() {
    if let Some(start) = ON_FRAME_THREAD.get() {
        start();
    }
}

/// What each of the layer's background worker threads calls first when
/// `LARP_BG_ISOLATE` is enabled (`larp-hle`'s placement: binds it to the
/// host's non-better cores, i.e. E-cores or secondary CCD).
static ON_BG_THREAD: OnceLock<fn()> = OnceLock::new();

/// Sets what each of the layer's background worker threads calls first.
pub fn on_background_thread(start: fn()) {
    let _ = ON_BG_THREAD.set(start);
}

/// Called first by each of the layer's background worker threads. No-op
/// unless `on_background_thread` was registered (`LARP_BG_ISOLATE=1` with
/// a non-empty non-better core mask).
pub(crate) fn background_thread() {
    if let Some(start) = ON_BG_THREAD.get() {
        start();
    }
}

/// Calls [`background_thread`] when background worker isolation is active,
/// otherwise falls back to [`frame_thread`] (preserving baseline
/// `LARP_BG_ISOLATE=0` placement for threads such as `larp-textures`).
pub(crate) fn background_thread_or_frame() {
    if let Some(start) = ON_BG_THREAD.get() {
        start();
    } else {
        frame_thread();
    }
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`LARP_D3D12_DEBUG=1` names
/// the command, on a D3D12 that has the layer).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    let mut removed = false;
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            removed = true;
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; no debug layer messages (LARP_D3D12_DEBUG=1, where the D3D12 has the layer; \
                 vkd3d-proton has none, and reports a fault in its own log with VKD3D_CONFIG=fault and \
                 VKD3D_DEBUG=err)",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // The card driver's dump of the fault, if Aftermath is on: written by
    // a thread of the driver's, which the end of the process would cut off.
    #[cfg(feature = "aftermath")]
    if removed {
        crate::aftermath::wait_dump();
    }
    // vkd3d-proton marks the device removed before it writes its fault
    // report (up to 5 s to see the loss, 1 s for the driver's report: its
    // `device.c`, `d3d12_device_report_fault`); ending the process at once
    // would cut the report off.
    if removed && let Some(config) = vkd3d_reports_faults() {
        tracing::error!("device removal: the process ends in 6 s, after vkd3d-proton's fault report (VKD3D_CONFIG={config})");
        std::thread::sleep(std::time::Duration::from_secs(6));
    }
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// `VKD3D_CONFIG`, if it asks vkd3d-proton for its fault report or its
/// breadcrumbs (`fault`, `breadcrumbs`, `breadcrumbs_sync`,
/// `breadcrumbs_trace`: whole names between commas or semicolons, as it
/// reads them).
fn vkd3d_reports_faults() -> Option<String> {
    let config = std::env::var("VKD3D_CONFIG").ok()?;
    config
        .split([',', ';'])
        .any(|o| o == "fault" || o == "breadcrumbs" || o == "breadcrumbs_sync" || o == "breadcrumbs_trace")
        .then_some(config)
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
/// Whether the host device runs native 16-bit shader operations: `None`
/// before the host device is made, or when the query failed.
static NATIVE_16BIT: OnceLock<Option<bool>> = OnceLock::new();

pub(crate) fn native_16bit_ops() -> Option<bool> {
    NATIVE_16BIT.get().copied().flatten()
}

pub(crate) fn host() -> Option<&'static Host> {
    static HOST: OnceLock<Option<Host>> = OnceLock::new();
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::error!(error = %e, "host device: no D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

/// Native driver blob compatibility for the adapter selected by D3D12.
pub(crate) fn windows_pipeline_identity(adapter: &IDXGIAdapter3, pix: bool) -> Option<WindowsIdentity> {
    // SAFETY: the live adapter fills a descriptor with value fields.
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    // The LUID addresses this adapter in the current boot. Windows returns a
    // device interface path, which identifies the instance across boots.
    let mut name = DISPLAYCONFIG_ADAPTER_NAME {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME,
            size: size_of::<DISPLAYCONFIG_ADAPTER_NAME>() as u32,
            adapterId: desc.AdapterLuid,
            id: 0,
        },
        ..Default::default()
    };
    // SAFETY: the header starts a writable packet of its declared size.
    let status = unsafe { DisplayConfigGetDeviceInfo((&raw mut name).cast()) };
    if status != 0 {
        tracing::debug!(status, "host adapter: no display device interface path");
        return None;
    }
    // SAFETY: DXGI accepts this IID to report the selected adapter's driver
    // package version, shared by its D3D9, D3D11 and D3D12 UMDs since WDDM 2.3.
    let driver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
        .inspect_err(|error| tracing::debug!(%error, "host adapter: no driver package version"))
        .ok()? as u64;
    adapter_identity(&desc, &name.adapterDevicePath, driver, pix)
}

fn adapter_identity(desc: &DXGI_ADAPTER_DESC1, name: &[u16], driver: u64, pix: bool) -> Option<WindowsIdentity> {
    if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32 != 0
        || desc.VendorId == 0
        || desc.DeviceId == 0
        || driver == 0
    {
        return None;
    }
    let end = name.iter().position(|&unit| unit == 0).filter(|&end| end != 0)?;
    let mut hash = blake3::Hasher::new();
    for id in [desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision] {
        hash.update(&id.to_le_bytes());
    }
    for &unit in &name[..end] {
        let unit = u8::try_from(unit).map_or(unit, |ascii| u16::from(ascii.to_ascii_lowercase()));
        hash.update(&unit.to_le_bytes());
    }
    Some(WindowsIdentity { adapter: *hash.finalize().as_bytes(), driver, pix })
}

#[cfg(test)]
#[test]
fn windows_pipeline_identity_uses_device_instance_across_luid_changes() {
    let mut desc = DXGI_ADAPTER_DESC1 { VendorId: 1, DeviceId: 2, ..Default::default() };
    let a = adapter_identity(&desc, &[65, 0], 1, false).unwrap();
    desc.AdapterLuid.LowPart = 3;
    desc.AdapterLuid.HighPart = 4;
    let restarted = adapter_identity(&desc, &[65, 0], 1, false).unwrap();
    let recased = adapter_identity(&desc, &[97, 0], 1, false).unwrap();
    let other_adapter = adapter_identity(&desc, &[66, 0], 1, false).unwrap();
    assert_eq!(a.adapter, restarted.adapter);
    assert_eq!(a.adapter, recased.adapter);
    assert_ne!(a.adapter, other_adapter.adapter);
    assert!(adapter_identity(&desc, &[0], 1, false).is_none());
    assert!(adapter_identity(&desc, &[65], 1, false).is_none());
    assert!(adapter_identity(&desc, &[65, 0], 0, false).is_none());
}

fn create() -> windows::core::Result<Host> {
    // Before the device: vkd3d-proton reads its options when it is made.
    crate::pipeline::prepare_host();
    // And PIX's capture libraries hook its making.
    crate::pix::load();
    // And NVIDIA's Aftermath takes no device made before it was enabled.
    #[cfg(feature = "aftermath")]
    crate::aftermath::enable();
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer under its switch, in every build: a fault that
        // shows only at a release build's frame times is looked for there.
        let debug = std::env::var_os("LARP_D3D12_DEBUG").is_some();
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "D3D12 debug layer: not available (LARP_D3D12_DEBUG)"),
            }
            // GPU-based validation (`LARP_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if std::env::var_os("LARP_D3D12_GBV").is_some()
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::debug!("D3D12 debug layer: GPU-based validation on (LARP_D3D12_GBV)");
            }
        }
        // Device-removed data (the command that faulted, the faulting
        // address), read when the device is removed.
        if dred_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!("device-removed data on (LARP_D3D12_DRED): breadcrumbs and page faults");
            } else {
                tracing::warn!("device-removed data asked (LARP_D3D12_DRED) but this D3D12 gave no settings for it");
            }
        }
        // Streamline, only on explicit opt-in (`LARP_FG_BACKEND=streamline`):
        // loaded before the device. Unset, nothing of it is loaded or run.
        if crate::slfg::backend_streamline() {
            crate::slfg::init();
        }
        let native = !on_wine();
        // PIX can also launch this process with the GPU capturer already loaded.
        let pix = native
            && (crate::pix::capturing() || GetModuleHandleW(w!("WinPixGpuCapturer.dll")).is_ok());
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
        let device = device.ok_or_else(windows::core::Error::empty)?;
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        let vendor = match adapter.as_ref().and_then(|a| a.GetDesc1().ok()) {
            Some(d) if d.VendorId == 0x10de => crate::pipeline::samplers::Vendor::Nvidia,
            Some(_) => crate::pipeline::samplers::Vendor::NonNvidia,
            None => crate::pipeline::samplers::Vendor::Unknown,
        };
        // Before anything else has a static sampler.
        crate::pipeline::samplers::prime(&device, vendor);
        crate::tdr::log();
        #[cfg(feature = "aftermath")]
        crate::aftermath::initialize(&device);
        enhanced_barriers(&device)?;
        // The runtime's background work (the driver compiling shaders again
        // on the "D3D Background Thread"s, for minutes after pipelines were
        // made or loaded) is left as it is: while those threads ran, the
        // same shot took 1,000-1,200 ms a frame, and 830-950 ms from the
        // moment they stopped (one run), but whether
        // the card is slower with the shaders it then keeps is not known.
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host device: wave lanes");
            larp_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
        }
        let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
        let native_16bit_supported = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS4,
                (&raw mut o4).cast(),
                size_of_val(&o4) as u32,
            )
            .is_ok()
            .then_some(o4.Native16BitShaderOpsSupported.as_bool());
        let _ = NATIVE_16BIT.set(native_16bit_supported);
        if let Some(native_16bit) = native_16bit_supported {
            tracing::info!(native_16bit, "host device: native 16-bit shader ops");
            larp_shader::emit::set_host_native16(native_16bit);
            if !native_16bit {
                tracing::warn!(
                    "host device: no native 16-bit shader operations (D3D12_OPTIONS4.Native16BitShaderOpsSupported): \
                     the shader replacements that use 16-bit floats are not used, and their programs run as translated, \
                     which can be slower."
                );
            }
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        // With Streamline's frame generation the direct queue is made through
        // its device proxy (the native queue behind it is ours to submit on).
        let queue: ID3D12CommandQueue = match crate::slfg::device_made(&device) {
            Some(queue) => queue,
            None => device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?,
        };
        let compute: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: crate::queues::COMPUTE_TYPE,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let compute_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let copy_queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        })?;
        let copy_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let tiles_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        // NVIDIA's graphics stages read user data at rows the driver cannot know
        // (`larp_shader::emit::USER_ZERO`), whichever way the device was chosen.
        let nvidia = vendor == crate::pipeline::samplers::Vendor::Nvidia;
        larp_shader::emit::set_host_nvidia(nvidia);
        if nvidia && larp_shader::emit::host_float_bits() != 0 {
            tracing::info!(
                bits = larp_shader::emit::host_float_bits(),
                "NVIDIA float forms enabled (LARP_HOST_FLOAT: FMax/FMin, med3 clamp, legacy_mul)"
            );
        }
        if native {
            set_windows_identity(adapter.as_ref().and_then(|adapter| windows_pipeline_identity(adapter, pix)));
        }
        tracing::info!("host device: D3D12 device made");
        Ok(Host {
            device,
            queues: [queue, compute],
            fences: [fence, compute_fence],
            submitted: Mutex::new([0; 2]),
            signalled: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            waited: Mutex::new([0; 2]),
            ordered: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            sends_made: std::sync::atomic::AtomicBool::new(false),
            sends_at: std::sync::atomic::AtomicU64::new(0),
            copy_queue,
            copy_fence,
            copy_sent: std::sync::atomic::AtomicU64::new(0),
            copy_waited: Mutex::new([0; 2]),
            tiles_fence,
            tiles_sent: std::sync::atomic::AtomicU64::new(0),
            tiles_waited: std::sync::atomic::AtomicU64::new(0),
            event,
            rtv_size,
            messages,
            presenter: Mutex::new(None),
            adapter,
        })
    }
}

/// What the host device must have for the layer's barriers: D3D12 enhanced
/// barriers (`D3D12_OPTIONS12.EnhancedBarriersSupported`), and its lists as
/// `ID3D12GraphicsCommandList7`, whose `Barrier` records them. The title's
/// barrier groups and the layer's own waits go to the host as enhanced
/// barriers (`crate::barriers`), and a title texture's host texture is
/// made in the layout the title names, which `ID3D12Device10` takes. The
/// error names the missing one; a device without it is no host device.
fn enhanced_barriers(device: &ID3D12Device) -> windows::core::Result<()> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: writes `options` of the given size.
    let ok = unsafe {
        device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut options).cast(), size_of_val(&options) as u32)
            .is_ok()
    };
    if !ok || !options.EnhancedBarriersSupported.as_bool() {
        return Err(windows::core::Error::new(
            DXGI_ERROR_UNSUPPORTED,
            "the host device has no D3D12 enhanced barriers (D3D12_OPTIONS12.EnhancedBarriersSupported), which \
             the layer requires",
        ));
    }
    device.cast::<ID3D12Device10>().map_err(|e| {
        windows::core::Error::new(
            e.code(),
            "the host device is no ID3D12Device10 (D3D12 enhanced barriers: a texture made in a layout), which the \
             layer requires",
        )
    })?;
    crate::allocators::closed_list(crate::allocators::DIRECT, device)?
        .cast::<ID3D12GraphicsCommandList7>()
        .map(drop)
        .map_err(|e| {
            windows::core::Error::new(
                e.code(),
                "the host device's command lists are no ID3D12GraphicsCommandList7 (D3D12 enhanced barriers), \
                 which the layer requires",
            )
        })
}

/// Places of a list's `held_lately`.
const HELD_LATELY: usize = 8;

/// Deduplicated per-list barrier layout entries: holds one `Arc<HostTexture>`
/// per unique texture named in the list rather than cloning per barrier entry.
#[derive(Default)]
struct StatedEntries {
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    index: FastMap<usize, u32>,
    log: Vec<(u32, [u32; 6], u32)>,
}

impl StatedEntries {
    fn clear(&mut self) {
        self.copies.clear();
        self.index.clear();
        self.log.clear();
    }
}

/// A host command list, recorded from allocators of the threads that open
/// it (`crate::allocators`).
pub(crate) struct HostList {
    pub(crate) list: ID3D12GraphicsCommandList,
    /// The same list as `ID3D12GraphicsCommandList7`, for its `Barrier`
    /// (`crate::barriers`): cast once when the list is made.
    pub(crate) list7: ID3D12GraphicsCommandList7,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Copies the list holds (`Deferred::copies_held`), each at the place
    /// its address falls on, 0 for none: [`HostList::hold_copy`] of one of
    /// them returns with no lock. Written with `deferred` locked, and
    /// emptied with it ([`HostList::clear`]), so a copy found here is held.
    held_lately: [std::sync::atomic::AtomicUsize; HELD_LATELY],
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// The title textures the list names, by host copy: by a use of a
    /// command of the title's ([`HostList::uses`]) or by a barrier of the
    /// title's ([`HostList::stated`]). The list moves none of them itself
    /// (`crate::barriers`): what it reads and writes is for the order
    /// between the host queues ([`Touch`]). Holding the copies keeps every
    /// texture the list names alive until it is reset, even if the title
    /// releases the resource first.
    named: Mutex<FastMap<usize, Named>>,
    /// The layouts the list's title barriers leave their textures in, in
    /// recorded order: host copy, subresource range, host layout. Applied
    /// to the textures when the list is submitted
    /// ([`HostList::layouts_submitted`]).
    entries: Mutex<StatedEntries>,
    /// The textures of the layer's own that the list has out of their
    /// resting state now, each with the state it is in
    /// ([`HostList::own_use`]): back there before the list closes.
    away: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>>,
    /// True when `away` may be non-empty, so `own_back` skips locking `away`
    /// on lists that never moved an owned texture.
    has_away: std::sync::atomic::AtomicBool,
    /// True after the list has been opened for recording and not yet cleared
    /// by `clear()`, so `reset()` skips a redundant second `clear()` on lists
    /// already cleared in `release()`.
    dirty: std::sync::atomic::AtomicBool,
    has_open_uses: std::sync::atomic::AtomicBool,
    /// The twins of depth textures the list's commands name
    /// ([`HostList::holds_twin`]), by twin.
    twins: Mutex<FastMap<usize, std::sync::Arc<crate::resource::Twin>>>,
    /// The pass that draws a depth plane's twin into the plane was
    /// recorded and left the list with its own heap, graphics root
    /// signature, pipeline, target, viewport, scissor and topology
    /// ([`HostList::pass_state_left`]).
    pass_state: std::sync::atomic::AtomicBool,
    /// How often the last use of a texture the list names changed
    /// ([`HostList::uses_key`]), and how often to one that writes it
    /// ([`HostList::texture_writes`]).
    uses_changed: std::sync::atomic::AtomicU64,
    texture_writes: std::sync::atomic::AtomicU64,
    /// The list that runs just before this one with the fills done on the
    /// card ([`fill_late`]), made when the list first has such fills:
    /// most lists never have one.
    prelude: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// For `crate::copyback`: the list that runs behind the submission
    /// this list ends, copying the textures read through readback buffers
    /// that it wrote, made when it is first needed.
    behind: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// The leases of the allocators the list, its prelude and its list
    /// behind were last recorded from ([`LEASE_LIST`], [`LEASE_PRELUDE`],
    /// [`LEASE_BEHIND`]), held until that recording is done with: the list
    /// is opened again, given back ([`HostList::release`]) or dropped. The
    /// list's is `None` once given back: it holds nothing to run then.
    leases: Mutex<[Option<crate::allocators::Lease>; 3]>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: Mutex<std::collections::BTreeSet<String>>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// A device-local buffer constant buffer views of the list read, filled by copies on the card ([`HostList::card_constants`]):
    /// the buffer, the bytes used, and whether it is in the constant buffer
    /// state (it decays to the common state when a submission has run).
    card_constants: Mutex<Option<(ID3D12Resource, u64, bool)>>,
    /// What those copies read: the host copy (its pointer) and the title
    /// addresses (from, to), for the order between the host queues
    /// ([`Touch`]).
    card_reads: Mutex<Vec<(usize, usize, usize)>>,
    /// Whether this list recorded ray-tracing traversal reads (`rt::structure`
    /// or `rt::heap_structures`) or acceleration-structure/positions writes
    /// (`rt::record_jobs` or `rt::copied`), for cross-queue ordering in [`Touch`].
    rt_read: std::sync::atomic::AtomicBool,
    rt_write: std::sync::atomic::AtomicBool,
    /// What the title's list holds that this host list does not show, as
    /// [`Repeat`] bits; set when a submission takes it ([`HostList::mark`]).
    repeat: std::sync::atomic::AtomicU8,
    /// The hudless copy this list recorded (`crate::hudless`), taken at its submission.
    hudless: std::sync::atomic::AtomicU64,
    /// With [`fill_late`]: fills of this submission done on the card, in its
    /// prelude: the scratch chunk and the offset in it, the host copy and
    /// the offset in its buffer, the bytes.
    card_fills: Mutex<Vec<(ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>>,
    /// With [`copy_late`]: the ranges of host copies this submission's
    /// card copies write (copy, address, bytes), declared as shaders'
    /// writes are (`Step::GpuWrite`) so that the flight's landing puts
    /// them into title memory. Set anew at each submission of the list.
    card_declared: Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>>,
    /// With [`refresh_late`]: the ranges of host copies this submission's
    /// card copies write from another copy (copy, address, bytes, the
    /// other copy), kept closed until the flight lands ([`Closed`]). Set
    /// anew at each submission of the list.
    card_closed: Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// The list's number ([`fresh_id`]), taken anew at every reset: two
    /// equal ones are the same list with no reset between.
    id: std::sync::atomic::AtomicU64,
    /// Moved wherever `Deferred::refreshed` is emptied while the list
    /// records: with [`HostList::id`], [`HostList::refresh_key`].
    refresh_epoch: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The title's occlusion queries recorded into it (`crate::query`).
    queries: crate::query::OnList,
    /// Its timestamps of the card's clock, for the profiler's zones
    /// (`crate::cardzones`).
    pub(crate) zones: crate::cardzones::OnList,
    /// The texts of the markers `note_op` and `note_program` set, in order
    /// (for device-removed data without marker texts), with the host GPU
    /// range a copy reads.
    notes: Mutex<Vec<Note>>,
    /// With `LARP_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// What `crate::barriers` keeps of the list's draws and barrier calls
    /// (`crate::barriers::Marks`).
    #[cfg(feature = "diagnostics")]
    barrier_marks: Mutex<crate::barriers::Marks>,
}

/// An allocator and a closed list of their own (the card copies' lists,
/// [`Host::own_pair`]).
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// The places in [`HostList::leases`].
const LEASE_LIST: usize = 0;
const LEASE_PRELUDE: usize = 1;
const LEASE_BEHIND: usize = 2;

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
pub(crate) const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads.
type Note = (String, Option<(u64, u64)>);

/// What a title list submitted holds beside its host list
/// (`crate::list`'s `taking`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    /// The title recorded a wait for earlier work (pipeline sync 0x420)
    /// into it: the title's setup lists, run before a list that reuses a
    /// transient page another queue, or this one earlier in the frame,
    /// released. Its submission goes behind everything submitted before it
    /// on both host queues.
    pub(crate) syncs: bool,
    /// It is submitted again with no reset since its last submission: its
    /// host list is one given back, which is not run, and the wait is
    /// recorded anew.
    pub(crate) again: bool,
    /// And its first submission did work besides its syncs, which is not
    /// run again.
    pub(crate) worked: bool,
}

/// What a list does with a title texture ([`HostList::named`]).
struct Named {
    /// Held until the list is reset.
    _copy: std::sync::Arc<crate::resource::HostTexture>,
    /// The list's last use of it ([`HostList::uses`]): the legacy state
    /// of a use that writes it, [`TEXTURE_READ`] for any that reads it, 0
    /// with none yet; and the states of the uses since that last changed,
    /// together.
    last: u32,
    seen: u32,
    /// A command of the list writes it, or a barrier of the title's in the
    /// list takes it to a layout the title writes it in.
    write: bool,
}

impl Named {
    fn of(copy: &std::sync::Arc<crate::resource::HostTexture>) -> Named {
        Named { _copy: copy.clone(), last: 0, seen: 0, write: false }
    }
}

/// The host states in which a texture is written (target, unordered
/// access, depth write, stream out, copy and resolve destination, video
/// writes, ray-tracing structure): a list whose uses of a texture have
/// none of them only reads it.
const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
pub(crate) const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
pub(crate) const PLANE_STEPS: &str = r#"
Texture2DArray<uint> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
pub(crate) const PLANE_FLOATS: &str = r#"
Texture2DArray<float> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with a pass for
/// each command that writes a twin of a depth plane (a handful a frame)
/// the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("larp"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("shaders of ours: one did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "depth planes: no pipeline to draw one from its twin; such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: `range` lives through serialization inside
        // `root_signature_from_params`; the PSO points at live data.
        unsafe {
            let range = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let root = root_signature_from_params(device, &[param])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: the list records
/// nothing of the title's after it, or has the title's state set again
/// (`HostList::pass_state_left`).
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    let slices = u32::from(of.DepthOrArraySize);
    let mips = u32::from(of.MipLevels);
    if slices == 0 || mips == 0 {
        return;
    }
    // Bind invariant descriptor heap, root signature, PSO and topology once
    // before the (slice, mip) loop instead of re-binding on every subresource.
    // SAFETY: an open list; the pass's heap, root signature and pipeline live
    // for the process.
    unsafe {
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
        );
    }
    for slice in 0..slices {
        for mip in 0..mips {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                crate::shows::wrote(cpu, Some(plane), "as a pass's view of a plane");
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of the subresources `sub` (a barrier's
/// range) of depth texture `depth` into its colour twin (`colour`) or of
/// the twin's into the depth texture, each side where a copy may read or
/// write it: textures of one size in one format family, which the host
/// copies as they are; or, for the twin of a stencil plane, that plane
/// alone and whole, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &crate::resource::HostTexture,
    twin: &crate::resource::Twin,
    sub: [u32; 6],
    colour: bool,
) {
    let whole = sub == crate::barriers::WHOLE;
    let [mips, slices, _] = depth.shape();
    let depth = &depth.texture;
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures of one shape.
        unsafe {
            if whole {
                list.CopyResource(to, from);
            } else if sub[1] == 0 {
                list.CopyTextureRegion(&subresource(to, sub[0]), 0, 0, 0, &subresource(from, sub[0]), None);
            } else {
                for slice in sub[2]..(sub[2] + sub[3]).min(slices) {
                    for mip in sub[0]..(sub[0] + sub[1]).min(mips) {
                        let index = mip + slice * mips;
                        list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &subresource(from, index), None);
                    }
                }
            }
        }
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let rows = &twin.through_rows;
    let planes = rows.len() as u32;
    if planes == 0 {
        return;
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`LARP_D3D12_DRED`, in every
/// build): the runtime keeps each list's commands by kind and how far the
/// card came in it, and names what a faulting address lies in. A diagnostics
/// build notes every command for it ([`HostList::note_op`]); a build
/// without, the program of each of the title's draws and dispatches
/// ([`HostList::note_program`]), so the report of either names the programs
/// the card stood in.
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_D3D12_DRED").is_some())
}

fn dred_markers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_D3D12_DRED")
            .ok()
            .is_some_and(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no" | "nomarkers"))
    })
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The indirect budget the lists spent since the last frame line (a run
/// late, as [`MESH_GROUPS`]): the most one list's run spent, and the runs
/// that spent all of it (their later records ran empty).
static BUDGET_SPENT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the clamp noted about the records it bounded (budget words 5 and
/// 6, taken as [`MESH_GROUPS`] is): those whose counts it changed, and
/// all.
static CLAMP_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`LARP_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `LARP_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_GPU_TIMING").is_some())
}

/// [`timing`] for the other modules.
#[cfg(feature = "diagnostics")]
pub(crate) fn timing_run() -> bool {
    timing()
}

/// The heap a host resource was made in, as the device says
/// (diagnostics): its type, and for a custom heap its memory pool (L0 the
/// PC's memory, L1 the card's) and CPU page property.
#[cfg(feature = "diagnostics")]
pub(crate) fn heap_kind(resource: &ID3D12Resource) -> String {
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: a plain query of a live resource.
    if unsafe { resource.GetHeapProperties(Some(&mut heap), None) }.is_err() {
        return "heap unknown (reserved?)".into();
    }
    match heap.Type.0 {
        1 => "default".into(),
        2 => "upload (PC memory)".into(),
        3 => "readback (PC memory)".into(),
        5 => "gpu-upload (card memory)".into(),
        4 => format!(
            "custom {} cpu-page {}",
            match heap.MemoryPoolPreference.0 {
                1 => "L0 (PC memory)",
                2 => "L1 (card memory)",
                _ => "pool unknown",
            },
            match heap.CPUPageProperty.0 {
                1 => "not-available",
                2 => "write-combine",
                3 => "write-back",
                _ => "unknown",
            }
        ),
        t => format!("type {t}"),
    }
}

/// Whether host objects are named: with device-removed data on, whose
/// report names the allocations a page fault hit; with NVIDIA's Aftermath
/// on (`crate::aftermath`, a build with the `aftermath` feature), whose dump names the resource a faulting
/// address lay in, alive or destroyed; or with `LARP_NAME_OBJECTS` set
/// (in every build), for a report taken outside the program: the same dump
/// through Nsight's crash-dump monitor (under vkd3d-proton the names reach
/// the driver only with `debug_utils` in `VKD3D_CONFIG`).
/// `crate::aftermath::wanted`, in a build with the `aftermath` feature.
fn aftermath_wanted() -> bool {
    #[cfg(feature = "aftermath")]
    return crate::aftermath::wanted();
    #[cfg(not(feature = "aftermath"))]
    false
}

pub(crate) fn names_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        dred_on() || aftermath_wanted() || std::env::var_os("LARP_NAME_OBJECTS").is_some()
    })
}

/// Names a host object for such a report ([`names_on`]).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if names_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    /// In a GPU upload heap ([`SCRATCH_ON_CARD`]): the card may copy into it
    /// ([`fill_late`]); an upload heap's buffer may only be read.
    card: bool,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

/// A list's scratch cursor before and after a grant
/// ([`HostList::scratch_view_in`]), for [`HostList::scratch_undo`].
#[derive(Clone, Copy)]
pub(crate) struct ScratchMark {
    before: (usize, u64),
    after: (usize, u64),
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk: most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;

// Lists share their scratch chunks: a list takes a chunk when it first
// needs one, a small one first, and gives all of them back when it is
// reset or dropped, for the next list ([`SPARE`]). A list that kept every
// chunk it ever took (4 MiB each) for as long as it lived, used or not,
// and the host lists of held submissions, which live for one submission,
// each making theirs anew: some 57 upload buffers of 4 MiB made, zeroed
// and freed per frame of gameplay.

/// The lists' scratch memory (what draws read of constant buffer views
/// filled at submission, root views not on a 256-byte line, made
/// rectangles, replay tables) is in the card's memory, mapped for the CPU
/// to write, where the host has such heaps.
///
/// Upload memory is where vkd3d-proton chooses: in the card's memory
/// through the large BAR, within a budget of a sixteenth of the card, as
/// long as nothing was ever made in a GPU upload heap; from the first such
/// buffer on (the walks' page directory, `crate::memory`, or windows with
/// [`crate::shadow`]'s mapped windows) every upload buffer made is in the
/// PC's memory ("UPLOAD_HEAP memory will not use ReBar memory because the
/// game has allocated memory from the GPU_UPLOAD_HEAP in the past",
/// `libs/vkd3d/memory.c`), and every draw's constants are read over the
/// bus. A buffer asked for in a GPU upload heap is in the card's memory
/// whatever was made before. The CPU only writes scratch memory (fills at
/// submission, tables when recording); nothing reads it back.
///
/// Scratch chunks made in the card's memory, and their bytes.
pub(crate) static SCRATCH_ON_CARD: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A buffer of `size` bytes for scratch memory: in the card's memory
/// ([`SCRATCH_ON_CARD`]) if the host can, else upload memory.
#[track_caller]
fn scratch_buffer(host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8, bool)> {
    if let Some((buffer, data)) = host.card_mapped_buffer(Pool::Bind, size) {
        crate::made::at("card-mapped buffer", size);
        SCRATCH_ON_CARD[0].fetch_add(1, Ordering::Relaxed);
        SCRATCH_ON_CARD[1].fetch_add(size, Ordering::Relaxed);
        return Some((buffer, data, true));
    }
    host.upload_buffer(Pool::Bind, size).map(|(buffer, data)| (buffer, data, false))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let t_chunk = if crate::list::thin::thin_stall_threshold_us() > 0 {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let (buffer, data, card) = scratch_buffer(host, size)?;
    if let Some(t) = t_chunk {
        crate::list::thin::note_take_chunk(t.elapsed().as_micros() as u64);
    }
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
        card,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            match spare.give(chunk, size, SPARE_MOST) {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
    /// The fetch inside flights ([`inflight_fetch`]), if it is on and was
    /// made.
    inflight: Option<CardInflight>,
}

/// What the fetch inside flights needs ([`inflight_fetch`], [`CARD_FETCH`]).
struct CardInflight {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// PC memory, mapped (buffer, mapping, bytes): dword 0 the counter of
    /// tickets, then one dword per dword of `CardWork::differs`, the entry
    /// of that piece.
    table: (ID3D12Resource, usize, u64),
    /// PC memory, mapped (buffer, mapping, slots of [`INFLIGHT_SLOT`]
    /// bytes): where the pieces come down.
    fetched: (ID3D12Resource, usize, u32),
    /// Every ticket below it belongs to a landed flight: its slot may be
    /// written over. Raised by the thread that lands flights; read when a
    /// compare's list is recorded (an older value only gives fewer slots).
    landed: u32,
    /// What fetches the old way brought (copy, offsets, and the highest
    /// send whose lists were surely on the queue ahead of the fetch: its
    /// order of the queue less one). A flight sent at or before that ran
    /// ahead of the fetch, so the CPU's side holds those bytes as the card
    /// had them after the flight, or newer: the flight's own slot is older
    /// there and is not merged there. Dropped once every flight sent up to
    /// it has landed.
    brought: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

pub(crate) fn root_param_constants(
    shader_register: u32,
    num_32bit_values: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
                Num32BitValues: num_32bit_values,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

pub(crate) fn root_param_descriptor(
    parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    shader_register: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: parameter_type,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// Serializes and creates a root signature from `params` without relying on
/// HLSL `[RootSignature(...)]`, which Wine's `vkd3d-shader` drops.
pub(crate) fn root_signature_from_params(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER],
) -> windows::core::Result<ID3D12RootSignature> {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    // SAFETY: `desc` points at the live `params` slice and the serialized
    // blob bytes are consumed completely before `blob` is dropped.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

pub(crate) fn card_compare_root_signature(
    device: &ID3D12Device,
) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 6),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// [`CARD_FETCH`]'s root signature: 8 constants, the copy, the tickets'
/// table, the slots and the compare's results.
pub(crate) fn card_fetch_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 8),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
        ],
    )
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, a group of 64 threads per 64 KiB piece (cut at
/// multiples of 64 KiB of title memory, as `Shadow::card_piece` cuts
/// them): `differs` gets a dword per piece, 1 where a byte differs. The
/// constants: the first piece, where the copy starts in its piece 0, the
/// copy's buffer in bytes (a multiple of 64 KiB), the pieces, the first
/// piece's dword in `differs` in bytes, and 0 (the hashes are stored) or
/// else compared with those stored (2: and then stored). `hashes` holds
/// 16 bytes per piece: the hash of its bytes when they were last sent up
/// (or hashed whole, the first time). The offsets are widened to 16 bytes;
/// buffers are multiples of 64 KiB, and a piece flagged for a byte just
/// outside the range costs a fetch that finds nothing.
///
/// The threads take the piece's 16-byte steps in turn, 64 each, and their
/// hashes are summed. One thread per piece made 4,096 loads one after the
/// other, so a pass took milliseconds however few its pieces, and a wide
/// one left the card's load units waiting. A change in the steps of one
/// thread always changes that thread's hash; the last mixing keeps changes
/// in several threads from cancelling out in the sum.
/// Written with structured buffers of dwords, the root signature
/// [`card_compare_root_signature`]'s, a group's hashes summed by its first
/// thread from shared memory, no atomics there: the author's
/// `ByteAddressBuffer`/`Load4` form and embedded root signature are not
/// taken by Wine's own compiler (vkd3d-shader, `D3DCOMPILER_DLL=`); under Wine
/// Microsoft's is loaded. Whether Wine's takes the shared memory and
/// the group barrier is not checked. A compile failure turns copies in the
/// card's memory off (`make_card_work`).
/// shortcut: the final mixing is not one-to-one, so a change in one thread's
/// steps changes its hash before that mixing, not certainly after it.

pub(crate) const CARD_COMPARE_WIDE: &str = r#"
cbuffer Span : register(b0) {
    uint first;
    uint skew;
    uint size;
    uint pieces;
    uint out_at;
    uint compare;
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> hashes : register(u0);
RWStructuredBuffer<uint> differs : register(u1);
groupshared uint4 part[64];
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint piece = first + group.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ ((t + 1u) * 0x9E3779B1u);
    [loop]
    for (uint at = lo + t * 16u; at < hi; at += 1024u) {
        uint w = at / 4u;
        uint4 v = uint4(now[w], now[w + 1u], now[w + 2u], now[w + 3u]);
        h = (h ^ v) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    // Two rounds in which every word goes into every other.
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h += h.yzwx;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h += h.zwxy;
    h ^= h >> 16;
    part[t] = h;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0u || group.x >= pieces) return;
    uint4 all = uint4(0u, 0u, 0u, 0u);
    [loop]
    for (uint i = 0u; i < 64u; i++) {
        all += part[i];
    }
    uint hw = piece * 4u;
    if (compare != 0u) {
        uint4 old = uint4(hashes[hw], hashes[hw + 1u], hashes[hw + 2u], hashes[hw + 3u]);
        differs[(out_at / 4u) + group.x] = any(all != old) ? 1u : 0u;
        if (compare == 2u) {
            hashes[hw] = all.x;
            hashes[hw + 1u] = all.y;
            hashes[hw + 2u] = all.z;
            hashes[hw + 3u] = all.w;
        }
    } else {
        hashes[hw] = all.x;
        hashes[hw + 1u] = all.y;
        hashes[hw + 2u] = all.z;
        hashes[hw + 3u] = all.w;
    }
}
"#;

/// Whether the pieces a flight's compare flags come down to the PC inside
/// the flight itself: with [`late`].
///
/// With the relay the thread that lands flights fetched the flagged pieces
/// with a list of its own on the host's queue, the one the submitting
/// thread keeps filling: the fetch ran behind every flight sent meanwhile.
/// Measured on an RTX 3070 Laptop: 140.9 ms a frame of that thread waiting
/// for fetches, for 63 pieces (3.2 MB) in about five fetches, some 28 ms a
/// fetch spent queued behind newer flights; and the submitting thread
/// waited 81.7 ms a frame in "title memory read" settles for that thread.
///
/// So the compare's list does the fetch: right behind the
/// compare, [`CARD_FETCH`] copies each piece it flagged into a slot of a
/// buffer in the PC's memory ([`CardInflight`]), so when the flight's fence
/// is reached its bytes are there, and the landing merges them
/// (`Shadow::card_merge_relay`) with no list, signal or wait of its own.
/// The merge's "fetched after" is the flight's own send number
/// (`CardPlan::sent_as`): see [`Host::relay_card_back`] for why that is
/// exact and when a landing falls back to the old fetch.
///
/// One run (RTX 5090, fetching inside flights): 1,446 pieces (89 MB) a frame merged with no
/// fetch of their own, none fetched the old way, none overflowing the
/// slots; the relay's waits for fetches went from 78.8 ms a frame (in an earlier run) to
/// 0, the settles for title memory read from 77 to 44 ms a frame, the frame
/// from 255-310 ms to 210-232 ms, the picture right. What it costs where
/// nothing is flagged: one dispatch of one group per compared piece, behind
/// the compare in the same list, that writes the piece's table entry.
fn inflight_fetch() -> bool {
    late()
}

/// The bytes of the PC's memory pieces fetched inside flights go to
/// ([`inflight_fetch`]): 64 MiB, 1,024 slots ([`inflight_slots`]). A
/// flight whose flagged pieces find no free slot lands the old way.
const INFLIGHT_FETCH_BYTES: u64 = 64 << 20;

/// A slot of [`CARD_FETCH`]: a 64 KiB piece as the compare cuts it, widened
/// to 16 bytes at both ends (one more 16-byte step where the copy does not
/// start at a multiple of 16 in its piece).
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;

/// The slots for `bytes` asked of [`INFLIGHT_FETCH_BYTES`]: one per 64 KiB,
/// rounded down to a power of two (at least 1, at most 2^15: the shader's
/// byte offsets into the slots are 32-bit), so that
/// `ticket % slots` runs on without a jump when the 32-bit ticket wraps
/// (2^32 is a multiple of it; with 1,023 slots it would jump by 4 and two
/// tickets in the air could share a slot). The buffer is `slots` times
/// [`INFLIGHT_SLOT`], a little over `bytes`.
pub(crate) fn inflight_slots(bytes: u64) -> u32 {
    let wanted = (bytes >> 16).clamp(1, 1 << 15);
    1u32 << (63 - wanted.leading_zeros())
}

/// [`CARD_FETCH`]'s table entry for a piece the compare did not flag.
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

/// Where piece `i` of `span` starts in its [`CARD_FETCH`] slot, as an
/// offset of the copy: the compare's lower bound of the piece, widened down
/// to 16 bytes ([`CARD_COMPARE_WIDE`], before clamping to the declared range).
/// What `Shadow::card_piece` gives for the piece lies at or above it, and
/// within [`INFLIGHT_SLOT`] of it.
pub(crate) fn inflight_piece_from(span: &crate::shadow::CardSpan, i: u32) -> usize {
    let lo = (span.first + i) as usize * 65536;
    let lo = lo.saturating_sub(span.skew as usize);
    lo & !15
}

/// Whether the ticket `k` of [`CARD_FETCH`]'s counter gets a slot, with
/// every ticket below `floor` landed and `slots` slots: the slot is
/// `k % slots`. The tickets of flights still in the air are at or above
/// `floor` (they are taken in the order the compares run, which is the
/// line's: two compares on different host queues are ordered by a wait,
/// [`meet`]; and flights land in the line's order), so two that get a
/// slot are fewer than `slots` apart and never share one. The arithmetic
/// of the shader.
pub(crate) fn inflight_gets_slot(k: u32, floor: u32, slots: u32) -> bool {
    k.wrapping_sub(floor) < slots
}

/// The fetch inside a flight ([`inflight_fetch`]), run in the compare's list
/// right behind the compare of a declared range (a UAV barrier between):
/// one group per piece (looping where a range has more than 65,535); where
/// `differs` flags the piece, its first thread takes a ticket of the
/// counter (`table`'s dword 0) and, if [`inflight_gets_slot`], the group
/// copies the piece, cut and widened as the compare hashes it, into slot
/// `ticket % slots` of `fetched`. Every piece's entry in `table` (dword 1 +
/// its dword in `differs`) is written: the ticket, also one that got no
/// slot (the landing repeats the test with the plan's `landed`), or
/// [`INFLIGHT_NONE`].
/// Written as [`CARD_COMPARE_WIDE`] is (structured buffers of dwords, the root
/// signature [`card_fetch_root_signature`]'s), not as the author's
/// `ByteAddressBuffer` form with an embedded root signature, which Wine's
/// own compiler does not take.
pub(crate) const CARD_FETCH: &str = r#"
#define SLOT 65552u
#define NONE 0xffffffffu
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint landed;   // every ticket below it is landed
    uint slots;    // slots of `fetched`
    uint groups;   // groups dispatched
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> differs : register(u0);
RWStructuredBuffer<uint> table : register(u1);
RWStructuredBuffer<uint> fetched : register(u2);
groupshared uint ticket;
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (differs[(out_at / 4u) + i] != 0u) {
                uint k;
                InterlockedAdd(table[0], 1u, k);
                entry = k;
            }
            table[1u + (out_at / 4u) + i] = entry;
            ticket = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket;
        GroupMemoryBarrierWithGroupSync();
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * (SLOT / 4u);
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                uint w = at / 4u;
                uint d = into + (at - lo) / 4u;
                fetched[d] = now[w];
                fetched[d + 1u] = now[w + 1u];
                fetched[d + 2u] = now[w + 2u];
                fetched[d + 3u] = now[w + 3u];
            }
        }
    }
}
"#;

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`late`], the number of this plan's send of changed ranges
    /// (`QUEUE_ORDER`); else 0.
    sent_as: u64,
    /// Whether the compare's list fetches the flagged pieces itself
    /// ([`inflight_fetch`]): every compared range has its [`CARD_FETCH`].
    inflight: bool,
    /// The `CardInflight::landed` its [`CARD_FETCH`] was told: which of its
    /// tickets got a slot ([`inflight_gets_slot`]).
    inflight_landed: u32,
}

/// What made a copy or fill step (`Step::Copy`, `Step::Fill`), for the
/// steps' counts (`crate::safecopy::steps_line`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StepFrom {
    /// The title's buffer-region copy (`list.rs`, `copy_buffer_region`).
    CopyRegion,
    /// The title's copy of a whole buffer (`list.rs`, `copy_resource`).
    CopyResource,
    /// A constant buffer view in a descriptor table (`draw.rs`).
    FillTable,
    /// A root constant buffer view not on 256 bytes (`draw.rs`,
    /// `root_view`).
    FillRoot,
    /// A block the list handed out to the title (`draw.rs`,
    /// `upload_view`).
    FillUpload,
    /// A texture copy's source footprint in a buffer (`list.rs`).
    FillFootprint,
}

impl StepFrom {
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 6;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ALL: [StepFrom; Self::N] =
        [Self::CopyRegion, Self::CopyResource, Self::FillTable, Self::FillRoot, Self::FillUpload, Self::FillFootprint];

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CopyRegion => "title buffer-region copies",
            Self::CopyResource => "title whole-buffer copies",
            Self::FillTable => "fills for table constant views",
            Self::FillRoot => "fills for root constant views not on 256 bytes",
            Self::FillUpload => "fills of upload blocks",
            Self::FillFootprint => "fills of texture copy footprints",
        }
    }
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes, what made
    /// it): the title's buffer copies, which later refreshes must see.
    Copy(usize, usize, usize, StepFrom),
    /// A copy of title memory into the list's own upload memory
    /// (destination, source, bytes, what made it).
    Fill(usize, usize, usize, StepFrom),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes. With who asked (diagnostics, `crate::askwhy`).
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize, Ask),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, reading title memory `(address, bytes)`.
    HostRead(usize, usize, Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings exactly a range (address, bytes) of a buffer's host copy up
    /// to date, copied whole from title memory with nothing asked of the
    /// guards: a root view read by the engine's size (`crate::rootsize`).
    /// The checks of submissions sent ahead ([`late`]) take it as a read of
    /// title memory, as they take a `Refresh`; it is never done on the card
    /// behind the flights ([`plan_card_order`]).
    Exact(std::sync::Arc<crate::shadow::Shadow>, usize, usize, Ask),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// The objects of `kept`, by interface pointer: each is kept once
    /// however often the list's commands name it.
    kept_ids: FastSet<usize>,
    /// Host copies whose card buffer is the layer's that the list's commands
    /// read or write, each once, by pointer ([`HostList::hold_copy`]).
    copies_held: FastMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
    /// Per-heap span snapshots attached to this list (`HostList::keep_heap_spans`).
    /// Keeps every shadow in the snapshot alive until the list's GPU submission
    /// completes without inserting thousands of duplicate `copies_held` entries;
    /// `Host::submit` materializes refreshes and open-object uses once per
    /// unique `(heap_id, frame, snapshot)` across submissions.
    heap_spans: Vec<(u64, u64, crate::descriptor::host::HeapSpans)>,
    /// Deferred `HeapPassTicket` handles from recording threads that observed
    /// another thread running the heap pass (`ClaimResult::Pending`) and
    /// continued recording without blocking; resolved in
    /// `resolve_pending_heap_spans` before `self.submitted` is locked.
    pending_heap_spans: Vec<(u64, u64, std::sync::Arc<crate::descriptor::host::HeapPassTicket>)>,
    /// What else the list's commands need alive until it has run: a DLSS
    /// feature it evaluated (`crate::dlss`).
    held: Vec<Box<dyn std::any::Any + Send>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: FastSet<(usize, usize, usize)>,
    /// Textures the list has used ([`HostList::first_use`]).
    textures: FastSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// For `crate::copyback`: the textures the list moved into a write
    /// state, by resource, with their host copies.
    wrote: FastMap<usize, std::sync::Arc<crate::resource::HostTexture>>,
    /// For `crate::copyback`: the copies into textures' readback buffers
    /// recorded behind the list's submission, counted once it has run.
    texture_backs: Vec<crate::copyback::Back>,
    /// For `crate::copyback`: the ranges of readback objects the list
    /// declared written, grouped by the copy for each generation.
    readbacks: Vec<crate::copyback::readbacks::Writes>,
    /// For `crate::copyback`: the copies of readback objects recorded
    /// behind the list's submission, landed once it has run.
    readback_backs: Vec<crate::copyback::readbacks::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The bytes of the indirect scratch buffer the clamps of this
    /// recording wrote, from its start ([`HostList::indirect_slot`]).
    indirect_used: u64,
    /// Buffer objects (`crate::bufobj`) the list used while a write lock
    /// on them was open, each once: their bytes go up at its submission.
    open_uses: Vec<std::sync::Arc<crate::bufobj::Object>>,
    /// Fills of table constant views done at the list's close instead of
    /// as steps (`crate::fillclose`).
    at_close: crate::fillclose::AtClose,
    /// Diagnostics: the constants the list reads in the heap view, and
    /// their bytes at its submission (`crate::constcheck`).
    #[cfg(feature = "diagnostics")]
    heap_constants: crate::constcheck::Held,
    /// Diagnostics, with the fed heap's check: the ranges of the fed heap
    /// the list's binds read, compared at its submission with what went up
    /// (`crate::heapfeed::Reads`).
    #[cfg(feature = "diagnostics")]
    fed_reads: crate::heapfeed::Reads,
    /// The list ends at a bottom-of-pipe value write that a queue may wait
    /// for (`crate::list`'s cut at such a write): its submission signals
    /// the host queue's fence right behind it ([`Host::submit`]).
    ends_at_write: bool,
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }
}

impl Deferred {
    /// What dropping it and taking a new one did, keeping the containers'
    /// capacity ([`Reuse`]): the counts of [`Drop`] first, then each field
    /// in the order of its declaration, the order they were dropped in.
    fn clear(&mut self) {
        let Deferred {
            copies,
            uploads,
            upload_bytes,
            kept,
            kept_ids,
            copies_held,
            heap_spans,
            pending_heap_spans,
            held,
            refreshed,
            textures,
            writes,
            backs,
            wrote,
            texture_backs,
            readbacks,
            readback_backs,
            budget_zeroed,
            indirect_used,
            open_uses,
            at_close,
            #[cfg(feature = "diagnostics")]
            heap_constants,
            #[cfg(feature = "diagnostics")]
            fed_reads,
            ends_at_write,
        } = self;
        ALIVE[6].fetch_sub(uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(*upload_bytes, Ordering::Relaxed);
        copies.reuse();
        if crate::perf_flags::opt_async_reset() && (!uploads.is_empty() || !kept.is_empty()) {
            /// Free-threaded D3D12 upload buffers and COM refs (`ID3D12Resource`,
            /// `ID3D12PipelineState`, `ID3D12RootSignature`, `ID3D12DescriptorHeap`)
            /// offloaded to `larp-reaper`.
            struct ReapedDeferred(Vec<ID3D12Resource>, Vec<windows::core::IUnknown>);
            // SAFETY: every object pushed into `Deferred::uploads` / `Deferred::kept`
            // is a free-threaded D3D12 COM interface.
            unsafe impl Send for ReapedDeferred {}
            impl Drop for ReapedDeferred {
                fn drop(&mut self) {
                    let pace = crate::perf_flags::opt_tex_pool()
                        && (self.0.len() + self.1.len()) > 16;
                    if pace {
                        let mut i = 0usize;
                        for u in self.0.drain(..) {
                            drop(u);
                            i += 1;
                            if (i & 15) == 0 {
                                std::thread::yield_now();
                            }
                        }
                        for k in self.1.drain(..) {
                            drop(k);
                            i += 1;
                            if (i & 15) == 0 {
                                std::thread::yield_now();
                            }
                        }
                    }
                }
            }
            let taken_uploads = std::mem::take(uploads);
            let taken_kept = std::mem::take(kept);
            let bytes = usize::try_from(*upload_bytes).unwrap_or(usize::MAX);
            reap(bytes, ReapedDeferred(taken_uploads, taken_kept));
        } else {
            uploads.reuse();
            kept.reuse();
        }
        *upload_bytes = 0;
        kept_ids.reuse();
        copies_held.reuse();
        heap_spans.reuse();
        pending_heap_spans.reuse();
        held.reuse();
        refreshed.reuse();
        textures.reuse();
        writes.reuse();
        backs.reuse();
        wrote.reuse();
        texture_backs.reuse();
        readbacks.reuse();
        readback_backs.reuse();
        *budget_zeroed = false;
        *indirect_used = 0;
        open_uses.reuse();
        at_close.reuse();
        #[cfg(feature = "diagnostics")]
        heap_constants.reuse();
        #[cfg(feature = "diagnostics")]
        fed_reads.reuse();
        *ends_at_write = false;
    }
}

/// The most bytes of capacity one container of a list's ([`Deferred`],
/// `crate::draw::State`) keeps across the list's reset; one that grew
/// past it is let go and starts empty, as every one did before. A list's
/// reset dropped every container, and each recording grew them again
/// (a run's profile: heap allocation 6% of the recording threads'
/// samples, with the vectors' and maps' growth among it). The bound keeps
/// one large recording from holding its memory for the run on a host list
/// that later records little (host lists move between the title's lists
/// through `crate::list`'s idle ones; rtoff1 had 887 alive), and bounds
/// what clearing a map costs (it walks the map's whole capacity). Not
/// measured: how large lists' containers grow.
pub(crate) const KEEP_BYTES: usize = 256 << 10;

/// The per-list maps' and sets' hasher: their keys are pointers,
/// addresses and small numbers the layer makes, each mixed once
/// (`crate::descriptor::stage::KeyHasher`) in place of SipHash.
pub(crate) type FastHash = std::hash::BuildHasherDefault<crate::descriptor::stage::KeyHasher>;
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, FastHash>;

/// Emptied for the next use, with its capacity kept up to [`KEEP_BYTES`].
/// The elements are dropped in the same order either way.
pub(crate) trait Reuse {
    fn reuse(&mut self);
}

impl<T> Reuse for Vec<T> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<T>()) > KEEP_BYTES {
            *self = Vec::new();
        } else {
            self.clear();
        }
    }
}

impl<K, V, S: Default> Reuse for std::collections::HashMap<K, V, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl<K, S: Default> Reuse for std::collections::HashSet<K, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<K>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each:
/// always but in the timing run (`LARP_GPU_TIMING`, which waits for
/// every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in one run a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// So a queue's submission is sent and joins a line of "flights"
/// ([`Flight`]); the thread goes on to the next one while the card runs.
/// A thread of its own ([`relay_worker`]) lands flights as soon as the
/// card has run them, in the order they were sent and without the
/// submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. Where the title, or our own preparing, can observe what
/// the flights do, [`Host::settle`] waits until that thread has landed
/// what is in the air. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a read-back or
///    map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]); a read that runs no code of ours waits only
///    until the flights that declared that memory have landed, not for
///    everything in the air (the walls of the first room were found drawn
///    in every run with this and in fewer than half without it);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, the title wrote a page of it since it was last
///    copied, and the bytes the title changed cannot be put in beside the
///    flights' writes ([`stale_under_flights`], below);
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the flights hold [`LATE_MOST`] host lists: it waits until there are
///    fewer, not until there are none.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind the fence signal right after the list that ends at the
/// write (the flight's own signal for a write no wait had named when it
/// was recorded), which is the order the wait asks for.
///
/// With every settle done on the thread that holds the submission lock
/// (wait for everything in the air, copy back with the card standing, only
/// then go on preparing) the frame stayed a relay: the card worked about
/// 242 ms of it and one thread prepared, waited and copied back for about
/// 220. What makes landing on another thread safe is in
/// `crate::shadow`'s notes on the relay (ranges counted per flight; a merge that never
/// stores into memory the card may be writing; sends to card copies
/// numbered) and here: flights land in the order of [`LINE`] by one
/// thread, so a later flight's results never reach title memory before an
/// earlier flight's; the compare on the card stores the hash it made, so
/// each flight's compare flags exactly what changed since the compare
/// before it, however late the pieces are fetched; the fetch goes to the
/// queue under [`QUEUE_ORDER`], which says which sends of title bytes the
/// card had received when it ran.
///
/// Where the title wrote a page that lies in a range a flight's shaders
/// may write, the bytes the title changed are found (the page as it is now
/// against what the copy held when the flight was prepared) and put into
/// the copy, and only those: what the flight's shaders write beside them
/// stays (`Shadow::merge_under_writes`). The flights are settled for it
/// only where that cannot be done: memory that is not write-watched, or a
/// copy in the card's memory with more changed runs than a submission
/// should send up one by one. Settling there instead settled the flights
/// five times a frame of twelve in one run, each time with the card's work
/// still to wait for: 172 ms a frame of waiting were left of 200. What
/// differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
///
/// The present is no point where flights are settled either. The copy to
/// the back buffer is sent as a flight of its own (`Host::execute_own`, a
/// list of its own for each present in the air) and the swap chain is told
/// to present behind it; the queue's call returns, and the card finishes
/// the frame while the title records the next one. What is left out with
/// it: the look whether the presented frame is black (diagnostics; it
/// reads the frame back at once). A frame that is saved or listed is
/// presented the old way. Once every second and a half a submission
/// settles the flights all the same, for the sweep that lets idle host
/// objects go (it needs nothing in the air).
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_GPU_TIMING").is_none())
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`late`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`late`]): who waits for that looks
/// again, and the lander ([`lander`]) takes their lists.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`late`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// The relay's last fetch of card copies' pieces on the graphics queue
/// ([`Host::relay_card_back`]): its fence, the value signalled behind it,
/// and the value the compute queue was last told to wait for
/// ([`Host::behind_fetch`]). Set and read with [`QUEUE_ORDER`] held.
struct FetchMark {
    fence: ID3D12Fence,
    value: u64,
    told: u64,
}
// SAFETY: a D3D12 fence (free-threaded).
unsafe impl Send for FetchMark {}
static RELAY_FETCH: Mutex<Option<FetchMark>> = Mutex::new(None);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`late`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line, with [`inflight_fetch`]: pieces merged
/// from the slots their flights fetched them to, their bytes, landings that
/// went the old way because a plan's pieces overflowed the slots, and
/// landings that fetched the old way (for any reason, overflow too).
static INFLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// After a fetch the old way taken with the queue's count at `after`, for
/// plans whose highest send is `landed`: up to which send the notes of
/// sends to card copies may go (`crate::shadow::relay_fetched`).
///
/// Without [`inflight_fetch`] every later merge is of a later fetch, whose
/// count is `after` or more: notes up to `after` are of no use, as before.
/// With it, a flight still in the air, sent before the fetch, merges its
/// own slot with "fetched after" its own send, which may be below `after`:
/// it needs the notes of the sends between, or it takes the title's bytes
/// that went up in them for its shaders' writes and puts its older card
/// bytes over them. (Flights 5, 6, 7 in the air; 5 lands the old way with
/// the count at 7; a title byte went up in send 7 into a piece 6's shaders
/// write; 6 lands from its slot, which holds that byte from before send 7.)
/// So the mark goes only to the landed plans' highest send: every flight
/// still to land was sent after it, and every later fetch the old way
/// takes a count at least that high. (`CardInflight::brought` is another
/// matter: the card's bytes the fetch put in the CPU's side, not the
/// title's.)
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    match (inflight, landed) {
        (false, _) => after,
        (true, Some(landed)) => landed.min(after),
        (true, None) => 0,
    }
}

/// The landed mark of [`CARD_FETCH`]'s tickets after ticket `k` landed: one
/// past `k` if that is ahead of `landed`, in wrapping order (tickets in the
/// air are always within 2^31 of the mark), else `landed`.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    if (next.wrapping_sub(landed) as i32) > 0 { next } else { landed }
}

/// With [`inflight_fetch`], after a landing merged (either way): the tickets
/// these plans' fetches took are landed, and their slots may be written
/// over. Plans land in the line's order and tickets are taken in the
/// order the compares run (a UAV barrier opens every compare's list, and
/// two compares on different host queues are ordered by a wait, [`meet`]),
/// which is the line's, so every ticket of a plan in the air is ahead of
/// these.
///
/// The counter is never reset and wraps after 2^32 tickets: the mark is
/// raised in wrapping order ([`inflight_raise`]), and the slots are a power
/// of two, so `k % slots` runs on across the wrap. shortcut: ticket
/// 0xffff_ffff reads as [`INFLIGHT_NONE`]; a flagged piece that draws it
/// copies nothing and its landing goes the old way, once every 2^32.
fn inflight_tickets_landed(plans: &[&CardPlan]) {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = work.as_mut() else {
        return;
    };
    let dwords = (work.differs.2 / 4) as usize;
    let Some(inflight) = work.inflight.as_mut() else {
        return;
    };
    // SAFETY: the mapping of the tickets; these plans' fetches have run.
    let table = unsafe { std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords) };
    for plan in plans.iter().filter(|p| p.inflight) {
        for r in plan.ranges.iter().filter(|r| r.compared) {
            for p in 0..r.span.pieces {
                if let Some(&k) = table.get((r.at + p) as usize)
                    && k != INFLIGHT_NONE
                {
                    inflight.landed = inflight_raise(inflight.landed, k);
                }
            }
        }
    }
    // Every flight still to land was sent after these: what fetches the old
    // way brought up to them concerns none of them.
    if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
        inflight.brought.retain(|b| b.3 > last);
    }
}

/// Of the line's things in order (a flight: its host queue and the value
/// signalled on that queue's fence behind it; a write or a signal behind a
/// flight: `None`): how many, from the front, can be landed when the card
/// has reached `completed` on each queue's fence: everything ahead of the
/// first flight it has not run. A later flight never lands before an
/// earlier one, whichever queue each ran on, and what follows a flight (its
/// bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<(usize, u64)>], completed: [u64; 2]) -> usize {
    line.iter().position(|f| f.is_some_and(|(q, f)| f > completed[q])).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`late`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> std::collections::HashSet<(usize, u32)> {
    flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect()
}

/// The most host lists in the air before the submitting thread waits for
/// fewer (128 stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, in three runs;
/// 32 settled the flights three times a
/// frame in one run and 64 still 1.3-1.7 times in another, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before.
const LATE_MOST: usize = 256;

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// Per host copy, ranges (address, end) a submission's card copies wrote
/// from another host copy ([`refresh_late`]), and that copy: kept closed
/// to the copy's refreshes until the submission lands, with nothing put
/// back into title memory from them (the other copy's own flight puts the
/// same bytes there). Until then they count as that other copy's writes
/// in the air.
type Closed = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>, std::sync::Arc<crate::shadow::Shadow>);

/// A submission's [`Closed`] ranges, from its lists' notes, each once.
fn closed_ranges(runs: &[&HostList]) -> Vec<Closed> {
    let mut out: Vec<Closed> = Vec::new();
    for list in runs {
        for (copy, address, len, from) in list.card_closed.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let range = (*address, *address + *len);
            match out.iter_mut().find(|(c, _, f)| std::sync::Arc::ptr_eq(c, copy) && std::sync::Arc::ptr_eq(f, from)) {
                Some((_, ranges, _)) => {
                    if !ranges.contains(&range) {
                        ranges.push(range);
                    }
                }
                None => out.push((copy.clone(), vec![range], from.clone())),
            }
        }
    }
    out
}

/// What flights' [`Closed`] ranges add to the line: (address, end) and
/// (owner, address, end), the owner the copy the bytes came from.
fn closed_in_line(closed: &[Closed]) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    closed
        .iter()
        .flat_map(|(_, ranges, from)| ranges.iter().map(move |&(a, b)| (std::sync::Arc::as_ptr(from) as usize, a, b)))
}

#[cfg(test)]
mod nvidia_blackwell_tests {
    use super::is_nvidia_blackwell_description;

    #[test]
    fn is_nvidia_blackwell_description_distinguishes_blackwell_from_ada_and_ampere() {
        for blackwell in [
            "NVIDIA GeForce RTX 5060 Laptop GPU",
            "NVIDIA GeForce RTX 5070 Ti",
            "NVIDIA GeForce RTX 5080",
            "NVIDIA GeForce RTX 5090",
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        ] {
            assert!(is_nvidia_blackwell_description(blackwell), "{blackwell}");
        }
        for other in [
            "NVIDIA GeForce RTX 4070 Ti SUPER",
            "NVIDIA GeForce RTX 4060 Ti",
            "NVIDIA GeForce RTX 3070 Ti",
            "Quadro RTX 5000",
            "NVIDIA RTX 5000 Ada Generation",
        ] {
            assert!(!is_nvidia_blackwell_description(other), "{other}");
        }
    }
}
/// A landed flight's declared ranges released: each declared range of a
/// copy once ([`crate::shadow::Shadow::copy_back_done`]), whether its
/// shaders write it (`back`), its card copies do ([`Closed`]), or both.
///
/// Each submission that declares a range counts once in the copy's
/// flights' counts, however it declares it (`writing` or `closing`, any
/// number of times). The landing released `back` and then each `Closed`
/// group: a range in both (a title buffer copy done on the card,
/// [`copy_late`], whose destination is also a piece of a refresh done on
/// the card, [`refresh_late`]) or in two groups was released twice, and
/// with another flight in the air holding it too, that flight's hold went
/// with it: the range open to refreshes (title bytes over what its
/// shaders write), its bytes taken again for a later snapshot, and with
/// nothing else declared the snapshot given back while that flight was
/// still to be compared with it.
///
/// The pages a flight's card copies wrote from another copy ([`Closed`])
/// keep that copy's bytes, and stay noted current, until the title writes
/// them: where the other copy's bytes were not the title's (bytes of it
/// the write watch did not flag, a merge left with title memory not
/// there), nothing takes the title's again.
///
/// With diagnostics, each range that is no longer held though a flight
/// still in the air declared it is said (`crate::shadow::RACE` 0), and
/// ranges that were released twice are counted (1) either way.
fn release(flight: &Flight) {
    let mut all: Vec<Declared> = flight.back.clone();
    for (shadow, ranges, _) in &flight.closed {
        match all.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
            Some((_, list)) => {
                for range in ranges {
                    if list.contains(range) {
                        let number = flight.number;
                        crate::shadow::race(1, || format!("flight {number}: {range:x?} both written and closed, or closed twice"));
                    } else {
                        list.push(*range);
                    }
                }
            }
            None => all.push((shadow.clone(), ranges.clone())),
        }
    }
    for (shadow, ranges) in &all {
        shadow.copy_back_done(ranges);
    }
    #[cfg(feature = "diagnostics")]
    {
        let open: Vec<(&std::sync::Arc<crate::shadow::Shadow>, (usize, usize))> = all
            .iter()
            .flat_map(|(shadow, ranges)| ranges.iter().map(move |&range| (shadow, range)))
            .filter(|(shadow, range)| !shadow.holds(*range))
            .collect();
        if open.is_empty() {
            return;
        }
        let line = line();
        for (shadow, range) in open {
            let held = line.line.iter().find_map(|item| match item {
                Late::Run(f)
                    if f.back.iter().any(|(s, r)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range))
                        || f.closed.iter().any(|(s, r, _)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range)) =>
                {
                    Some(f.number)
                }
                _ => None,
            });
            if let Some(later) = held {
                let number = flight.number;
                crate::shadow::race(0, || format!("flight {number} released {range:x?}, which flight {later} in the air declared"));
            }
        }
    }
}

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    /// The host queue its lists went to (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// Ranges its card copies wrote from other copies ([`Closed`]).
    closed: Vec<Closed>,
    /// Title memory ranges written by its texture read-backs on landing.
    backs: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, what, bytes, and the value of
    /// its host queue's fence signalled behind the list that holds the
    /// write (at most `fence`: a list that ends at a write a queue may wait
    /// for ends a group of the submission's lists, [`Host::submit`]).
    writes: Vec<(usize, crate::queue::Written, usize, u64)>,
    /// What its lists touch, for the other host queue's work sent while
    /// it may run.
    touch: Option<Box<Touch>>,
    /// The marks of its lists of the layer's own (`crate::cardzones`).
    layers: Vec<crate::cardzones::Layer>,
    /// How its lists were sent (`crate::cardzones::sent_at`).
    sent_at: crate::cardzones::Sending,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The host queue its lists run on (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    closed: Vec<Closed>,
    backs: Vec<(usize, usize)>,
    /// As [`Sent`]'s.
    touch: Option<Box<Touch>>,
    /// As [`Sent`]'s, landed with its lists.
    layers: Vec<crate::cardzones::Layer>,
    /// As [`Sent`]'s.
    sent_at: crate::cardzones::Sending,
}

/// What a submission's own work beside the title's commands did, for the
/// order between the host queues: the title textures its copies of
/// textures read back (`crate::copyback::behind`) took to a copy layout
/// and back (by host copy), and the host copies its fills on the card
/// read.
#[derive(Default)]
struct PreludeNotes {
    moves: Vec<usize>,
    read: Vec<usize>,
}

/// A texture as a submission uses it ([`Touch`]).
#[derive(Clone, Copy)]
struct TexUse {
    /// A list writes it ([`Named`]'s); else the lists only read it or
    /// state its layout.
    write: bool,
    /// The layer takes it to a copy layout and back behind the lists, for
    /// the copy of a texture read back (`crate::copyback::behind`): the
    /// one layout change that is not the title's.
    bracket: bool,
}

/// What a submission's lists and the layer's work in them touch, as far as
/// the layer tracks it: the textures they name and those the layer takes
/// to a copy layout, the ranges of host copies they bring up to date
/// and those their shaders and card copies write, what the layer's copies
/// on the card read, the copies of memory the GPU owns they name, the
/// copies their compare in the card's memory reads, the copies their fills
/// on the card read. What shaders read through views they pick from a heap
/// by a computed index is not in it.
#[derive(Default)]
struct Touch {
    textures: FastMap<usize, TexUse>,
    /// By host copy (its pointer): title address ranges, sorted and joined.
    reads: FastMap<usize, Vec<(usize, usize)>>,
    writes: FastMap<usize, Vec<(usize, usize)>>,
    /// What the layer's copies on the card read ([`HostList::card_constants`],
    /// the card copies of [`refresh_late`]).
    steps: FastMap<usize, Vec<(usize, usize)>>,
    /// Copies of memory the GPU owns and buffer objects the lists name
    /// (read or written: not told apart).
    held: FastSet<usize>,
    /// The host copies the compare in the card's memory reads.
    card: FastSet<usize>,
    /// The host copies the fills of [`fill_late`] read in the preludes.
    fills: FastSet<usize>,
    /// Whether any list in this submission read or wrote host ray-tracing
    /// acceleration structures / positions pools.
    rt_read: bool,
    rt_write: bool,
    /// The value of its host queue's fence signalled last before its
    /// lists: its marks (the signals behind its groups,
    /// [`Host::send_groups`]) and its fence are above it, and no other
    /// signal of that queue lies between them ([`bracketed`]).
    from: u64,
}

impl Touch {
    /// Of the lists `runs` of a submission, with its compare `card` and
    /// what its own work did, `noted`; `from`, its host queue's fence value
    /// signalled last before its lists.
    fn of(runs: &[&HostList], card: Option<&CardPlan>, noted: &PreludeNotes, from: u64) -> Touch {
        use std::sync::Arc;
        let mut t = Touch { from, ..Touch::default() };
        let add = |to: &mut FastMap<usize, Vec<(usize, usize)>>, shadow: usize, from: usize, end: usize| {
            to.entry(shadow).or_default().push((from, end));
        };
        for list in runs {
            t.rt_read |= list.rt_read.load(Ordering::Relaxed);
            t.rt_write |= list.rt_write.load(Ordering::Relaxed);
            for (&key, n) in list.named.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).write |= n.write;
            }
            {
                let deferred = list.deferred();
                for step in &deferred.copies {
                    match step {
                        Step::Refresh(shadow, address, len, _) | Step::Exact(shadow, address, len, _) => {
                            add(&mut t.reads, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        Step::GpuWrite(shadow, address, len) => {
                            add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        _ => {}
                    }
                }
                for &key in deferred.copies_held.keys() {
                    t.held.insert(key);
                }
            }
            for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
            }
            for (shadow, address, len, from) in list.card_closed.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
                add(&mut t.steps, Arc::as_ptr(from) as usize, *address, *address + *len);
            }
            for &(shadow, from, end) in list.card_reads.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                add(&mut t.steps, shadow, from, end);
            }
        }
        // The layer's own: a texture taken to a copy layout and back.
        for &key in &noted.moves {
            t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).bracket = true;
        }
        t.fills.extend(noted.read.iter().copied());
        if let Some(plan) = card {
            t.card.extend(plan.ranges.iter().map(|r| Arc::as_ptr(&r.shadow) as usize));
        }
        for ranges in t.reads.values_mut().chain(t.writes.values_mut()).chain(t.steps.values_mut()) {
            *ranges = crate::shadow::joined(std::mem::take(ranges));
        }
        t
    }

    /// Whether the submission names host copy `shadow` at all.
    fn names(&self, shadow: usize) -> bool {
        self.held.contains(&shadow)
            || self.reads.contains_key(&shadow)
            || self.writes.contains_key(&shadow)
            || self.steps.contains_key(&shadow)
            || self.card.contains(&shadow)
            || self.fills.contains(&shadow)
    }
}

/// What a submission and a flight of the other host queue the card may
/// still run share ([`meet`]).
#[derive(Default)]
struct Shared {
    /// The submission's work goes behind the flight.
    order: bool,
    /// Of that, a texture one of the two writes by a title command, and a
    /// range of a host copy one writes and the other touches: the pairs the
    /// title's own fences are to order between its queues.
    textures: bool,
    ranges: bool,
    /// Both name a copy of memory the GPU owns or a buffer object (reads
    /// and writes not told apart).
    held: bool,
}

/// Whether submission `a` must go behind flight `b` of the other host
/// queue, by what both touch as the layer tracks it (the rule is the same
/// either way round):
/// - a texture both name, one of the two writing it, or taking it to a
///   copy layout and back for a copy back (a layout change of the layer's
///   own on one queue may not meet a use on the other). A layout change a
///   barrier of the title's states is no reason: it stands on the host
///   where it stands on the console, and the title orders it against its
///   other queue's uses by its fences as it does there;
/// - a range of a host copy one writes and the other reads or writes;
/// - a host copy one writes that the other's layer copies on the card,
///   compare in the card's memory or fills on the card read;
/// - a fill of one over a copy the other's compare reads;
/// - two compares in the card's memory, whatever copies they read: the
///   fetch behind a compare takes its tickets on the card in the order the
///   lists run, and the landings count on that being the line's order
///   ([`inflight_tickets_landed`]).
///
/// Copies of memory the GPU owns and buffer objects both name are not a
/// reason: in a list the layer neither copies into them nor moves them
/// (its sends to them go ahead of a submission's lists, ordered by
/// [`Host::graphics_send`] and the compute queue's wait for the sends), so
/// what both do there is the title's commands, ordered by its fences as on
/// the console. They are counted.
fn meet(a: &Touch, b: &Touch) -> Shared {
    let mut s = Shared::default();
    for (k, u) in &a.textures {
        let Some(v) = b.textures.get(k) else { continue };
        if u.write || v.write {
            s.order = true;
            s.textures = true;
        } else if u.bracket || v.bracket {
            s.order = true;
        }
    }
    for (x, y) in [(a, b), (b, a)] {
        for (k, w) in &x.writes {
            if y.reads.get(k).is_some_and(|r| ranges_meet(r, w)) || y.writes.get(k).is_some_and(|r| ranges_meet(r, w)) {
                s.order = true;
                s.ranges = true;
            }
            if y.steps.get(k).is_some_and(|r| ranges_meet(r, w)) || y.card.contains(k) || y.fills.contains(k) {
                s.order = true;
            }
        }
        if x.fills.iter().any(|k| y.card.contains(k)) {
            s.order = true;
        }
    }
    if !a.card.is_empty() && !b.card.is_empty() {
        s.order = true;
    }
    // Order cross-queue ray-tracing structure/positions writes against any RT
    // read or write on the other queue (non-RT compute still overlaps freely).
    if (a.rt_write && (b.rt_read || b.rt_write)) || (b.rt_write && a.rt_read) {
        s.order = true;
    }
    s.held = a.held.iter().any(|k| b.names(*k)) || b.held.iter().any(|k| a.names(*k));
    s
}

/// The textures of submission `t` that the layer takes to a copy layout
/// and back for a copy back and that its lists do not write, which a
/// flight of the other host queue may read through a view picked from a
/// heap (which no [`Touch`] holds): each asks the wait for every flight of
/// the other queue. A texture the submission writes by the title's
/// commands is not asked about: the title orders its writes against every
/// read on its other queues by its fences. Nor is a layout change a
/// barrier of the title's states ([`meet`]). `newest` is the newest flight
/// of the other queue the submission is not behind yet: one that names the
/// texture is behind every flight before it on its queue, and [`meet`]
/// puts the submission behind it.
fn untold(t: &Touch, newest: &Touch) -> u32 {
    t.textures.iter().filter(|(k, u)| u.bracket && !u.write && !newest.textures.contains_key(*k)).count() as u32
}

/// The other way round from [`untold`]: the textures flight `f` of the
/// other host queue takes to a copy layout and back for a copy back that
/// submission `t`, sent after it, does not name, which `t`'s lists may
/// reach through a view picked from a heap: each asks the wait for all of
/// `f`. The copy back follows `f`'s last list, behind every mark of `f`'s
/// (the signals behind its groups, [`Host::send_groups`]), so a value wait
/// of the title's met at a mark of `f`'s puts `t` behind `f`'s lists up to
/// it and not behind the copy back. A texture `f` writes by the title's
/// commands is asked about only where the title's waits put `t` behind a
/// mark of `f`'s (`floor`, the fence value of `f`'s queue they put it
/// behind, [`Host::title_ordered`], above `f`'s `from`): the title orders a
/// use of it on its other queues behind the write by its fences, and a use
/// behind none of `f` would meet the write on the console. One `f` does
/// not write (a first copy into a buffer just asked for) is asked about
/// whatever the title's waits. A texture `t` names is [`meet`]'s.
fn bracketed(t: &Touch, f: &Touch, floor: u64) -> u32 {
    let into = floor > f.from;
    f.textures.iter().filter(|(k, u)| u.bracket && (into || !u.write) && !t.textures.contains_key(*k)).count() as u32
}

/// [`Host::graphics_lists`] and [`Host::compute_lists`]: submission `t` to
/// host queue `queue` against `flights` of the other queue, those above
/// the title's order (oldest first; `waited`: the other queue's fence value
/// `queue` was told to wait for so far; `floor`: the one the title's waits
/// put `t` behind, [`Host::title_ordered`]). The newest flight it shares
/// something with ([`meet`]; 0: none), and where [`untold`] found textures
/// the newest flight does not name or [`bracketed`] textures of a flight
/// `queue` is not behind yet, the newest such flight with what each found.
/// The pairs the title's waits leave unordered are counted.
fn across(
    queue: usize,
    t: &Touch,
    flights: &[(u64, Option<&Touch>)],
    waited: u64,
    floor: u64,
) -> (u64, Option<(u64, [u32; 2])>) {
    let mut shared = 0;
    let mut pairs = [0u64; 3];
    let (mut latest, mut found) = (0, [0u32; 2]);
    for &(fence, other) in flights {
        let Some(other) = other else {
            shared = fence;
            continue;
        };
        let s = meet(t, other);
        if s.order {
            shared = fence;
        }
        for (n, on) in pairs.iter_mut().zip([s.textures, s.ranges, s.held]) {
            *n += u64::from(on);
        }
        if fence > waited {
            let n = bracketed(t, other, floor);
            if n > 0 {
                latest = fence;
                found[1] += n;
            }
        }
    }
    crate::queues::unordered(queue, pairs);
    if let Some(&(fence, Some(newest))) = flights.last()
        && fence > waited
    {
        let n = untold(t, newest);
        if n > 0 {
            latest = fence;
            found[0] = n;
        }
    }
    (shared, (latest > 0).then_some((latest, found)))
}

/// Whether `ranges` (sorted and joined, of one host copy) meet any of
/// `other`'s.
fn ranges_meet(ranges: &[(usize, usize)], other: &[(usize, usize)]) -> bool {
    other.iter().any(|&(from, to)| touches(ranges, from, to))
}

/// One thing in the line of what waits for the card, in order. (A few
/// dozen in the line at most: the flights' size is not worth a box.)
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what,
    /// bytes, and the value of the flight's host queue fence from which the
    /// card has run everything before the write ([`Sent`]'s `writes`).
    Write(usize, crate::queue::Written, usize, u64),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and read-backs may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// `written` by owner (`Shadow` pointer, or `0` for read-backs), joined
    /// per owner so an aliased `Shadow` refresh sees writes of other copies.
    by_copy: Vec<(usize, usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of landed flights, with when they landed: reset and given
    /// back by the lander ([`lander`]), on no thread a settle or the frame
    /// waits for. Only the relay adds to it, once the card has run them.
    landed: Vec<(std::time::Instant, Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`late`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
}

// Bottom-of-pipe writes still in flight or being landed (labels, fence
// values: `Late::Write`) do not hold back a submission whose CPU-side
// reads touch them: 18-34 such writes are in the air each frame, and if
// one sits inside a range refreshed every submission (the frame heap,
// say) nearly every submission would wait; where they lie has not been
// looked at in a run.

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    by_copy: Vec::new(),
    lists: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..; 3, 9 and 11 unused);
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, another host copy).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Diagnostics, since the last frame-rate line: the settles for title
/// memory read with the relay: settles, flights in the air
/// when each began, flights still in the air when each ended, microseconds
/// waited, microseconds of the relay's waits for fetches of card copies'
/// pieces that ended meanwhile, settles that left nothing in the air (the
/// card had nothing of ours queued when the submission went on preparing).
/// Then the settles made for the sweep ([`SWEEP_SETTLE_MS`]) and their
/// microseconds. Then, of the settling submissions' steps, those before
/// the first that the flights block (which could be done while waiting),
/// and all of them.
#[cfg(feature = "diagnostics")]
static READ_SETTLES: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Diagnostics, since the last frame-rate line: the first step of a
/// settling submission that the flights block, by kind: a fill of upload
/// memory whose bytes only one host copy's shaders may write (so a copy on
/// the card, behind the flights, would read them as the fill does after
/// the settle), another fill, a title buffer copy, a read of ours, a
/// refresh of a copy over bytes another copy's shaders write, a step of
/// ours that may write title memory; then the bytes that step reads, and
/// the bytes of the declared shader writes it meets.
#[cfg(feature = "diagnostics")]
static READ_FIRST: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Diagnostics: [`READ_FIRST`] for `step`, the first that the flights
/// block.
#[cfg(feature = "diagnostics")]
fn read_first(step: &Step, written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let (kind, from, len) = match step {
        &Step::Fill(_, src, len, _) => {
            let only = crate::shadow::find(src as u64, len as u64).is_some_and(|c| {
                let owner = std::sync::Arc::as_ptr(&c) as usize;
                by_copy.iter().filter(|&&(_, a, b)| a < src + len && src < b).all(|&(o, _, _)| o == owner)
            });
            (if only { 0 } else { 1 }, src, len)
        }
        &Step::Copy(_, src, len, _) => (2, src, len),
        &Step::HostRead(src, len, _) => (3, src, len),
        &Step::Refresh(_, at, len, _) => (4, at, len),
        &Step::Exact(_, at, len, _) => (4, at, len),
        _ => (5, 0, 0),
    };
    READ_FIRST[kind].fetch_add(1, Ordering::Relaxed);
    READ_FIRST[6].fetch_add(len as u64, Ordering::Relaxed);
    let met: usize = written.iter().filter(|r| r.0 < from + len && from < r.1).map(|r| r.1 - r.0).sum();
    READ_FIRST[7].fetch_add(met as u64, Ordering::Relaxed);
}

/// Diagnostics: a settle for title memory read under way ([`READ_SETTLES`]).
#[cfg(feature = "diagnostics")]
struct ReadSettle {
    started: std::time::Instant,
    fetching: u64,
}

#[cfg(feature = "diagnostics")]
impl ReadSettle {
    fn flying() -> u64 {
        line().line.iter().filter(|l| matches!(l, Late::Run(_))).count() as u64
    }

    fn begin(runs: &[&HostList]) -> Self {
        READ_SETTLES[1].fetch_add(Self::flying(), Ordering::Relaxed);
        let (written, by_copy) = {
            let line = line();
            (line.written.clone(), line.by_copy.clone())
        };
        let (mut before, mut total) = (None, 0u64);
        for list in runs {
            for step in &list.deferred().copies {
                if before.is_none() && blocked_by_steps(&written, &by_copy, std::iter::once(step)).is_some() {
                    before = Some(total);
                    read_first(step, &written, &by_copy);
                }
                total += 1;
            }
        }
        READ_SETTLES[8].fetch_add(before.unwrap_or(total), Ordering::Relaxed);
        READ_SETTLES[9].fetch_add(total, Ordering::Relaxed);
        ReadSettle {
            started: std::time::Instant::now(),
            fetching: RELAY_STATS[3].load(Ordering::Relaxed),
        }
    }

    fn end(self) {
        let left = Self::flying();
        READ_SETTLES[0].fetch_add(1, Ordering::Relaxed);
        READ_SETTLES[2].fetch_add(left, Ordering::Relaxed);
        READ_SETTLES[3].fetch_add(self.started.elapsed().as_micros() as u64, Ordering::Relaxed);
        READ_SETTLES[4].fetch_add(RELAY_STATS[3].load(Ordering::Relaxed).saturating_sub(self.fetching), Ordering::Relaxed);
        READ_SETTLES[5].fetch_add(u64::from(left == 0), Ordering::Relaxed);
    }
}

/// With the present sent ahead ([`late`]): at least this many
/// milliseconds between the settles made so that the sweep finds nothing
/// in the air. Each settles every flight, with the card's work and the
/// copy-back still to wait for: one run (3.6 frames a second) made 0.2 a
/// frame, 15 ms a frame of waiting. A longer time keeps idle host objects
/// (copies of windows) that long before they are let go.
const SWEEP_SETTLE_MS: u64 = 5000;

/// What the flights in the air may write ([`Line`]'s `written` and
/// `by_copy`) as they were last changed, written under the line's lock
/// ([`in_air_changed`]): the recording threads ask at every constant view,
/// and do not wait for the line or for each other.
#[allow(clippy::type_complexity)]
static IN_AIR: std::sync::RwLock<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> =
    std::sync::RwLock::new((Vec::new(), Vec::new()));

/// The line's `written` and `by_copy` are these now.
fn in_air_changed(written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let mut now = IN_AIR.write().unwrap_or_else(|e| e.into_inner());
    now.0.clear();
    now.0.extend_from_slice(written);
    now.1.clear();
    now.1.extend_from_slice(by_copy);
}

/// Whether title memory `[from, to)` lies in what flights in the air may
/// write (with [`late`]).
pub(crate) fn flights_write(from: usize, to: usize) -> bool {
    touches(&IN_AIR.read().unwrap_or_else(|e| e.into_inner()).0, from, to)
}

/// Whether what flights in the air may write of title memory `[from, to)`
/// is all written through the host copy `copy` (its shaders write that
/// copy's buffer; a texture read-back, or another copy over the same bytes,
/// lands in title memory only, so `copy`'s card side would not hold it).
pub(crate) fn flights_write_only(copy: &crate::shadow::Shadow, from: usize, to: usize) -> bool {
    let owner = copy as *const crate::shadow::Shadow as usize;
    let now = IN_AIR.read().unwrap_or_else(|e| e.into_inner());
    now.1
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .all(|&(o, _, _)| o == owner)
}

/// Whether a fill of upload memory (`Step::Fill`: a table's or a root
/// constant buffer view in the list's scratch memory) that reads bytes a
/// flight's shaders write is done on the card instead of settling the
/// submission (with the relay's exact mode).
///
/// When the submission is planned ([`plan_card_order`]): if only one host
/// copy's shaders write those bytes, no bottom-of-pipe write lands in them,
/// the list's scratch is in a GPU upload heap, and no list of the
/// submission before this one declares a write of those bytes, then at its
/// turn the copy's range is refreshed (around what the shaders write) and
/// the card copies the bytes from the copy's buffer into the scratch in the
/// list's prelude, behind the flights (on the same host queue by its
/// order, on the other by a wait, [`meet`]), as
/// [`HostList::card_constants`] does for what it sees at recording. A fill where that cannot be done
/// (or whose copy the title wrote under the flights' writes, found after
/// the submission's write-watch asking: [`recheck_plan`]) is done on the
/// CPU at its turn as before, the flights it meets waited for just before
/// its list's steps: the lists before it are prepared meanwhile, and by
/// then those flights have often landed. (The first form of the switch
/// waited at the fill itself, with its list's steps held, which a landing
/// that needs the same list's steps could not get past.)
///
/// Two runs: 2.0 and 1.0 settles for title memory read a frame began at
/// such a fill. A third (with the first form of the switch, which waited at
/// the fill itself where it could not copy on the card): the fill settles
/// were gone, and the fills' line counted none met at their turn: the
/// only way that line counts nothing is that by then the flights they met
/// at the start of the submission had landed, so the fills were done on
/// the CPU, after the landing, with the right bytes.
/// The line now also counts the fills that met flights' writes when their
/// submission began.
pub(crate) fn fill_late() -> bool {
    late()
}

/// Since the last frame-rate line, with [`fill_late`]: fills done on the
/// card, waits before a list for its fills' flights and their time
/// (microseconds), fills that met a flight's writes when their submission
/// began; the bytes the card copied, and the preludes that did.
static FILL_LATE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Since the last frame-rate line: tables' constant views in the fed
/// graphics heap read where they are, in the heap view
/// (`crate::draw`'s `table_constants`).
#[cfg(feature = "diagnostics")]
pub(crate) static CONSTANTS_IN_PLACE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Constant views whose bytes are in a buffer on the card
/// (`crate::draw` `table_constants`, `root_view`). Tables' views of what
/// flights write: bound where they are, copied for not lying on 256 bytes,
/// copied for the view's room; the same three of memory the GPU owns; root
/// views of memory the GPU owns not on 256 bytes, copied; of the tables'
/// views not on 256 bytes, those whose title address is on 256 bytes and
/// those inside a piece (`crate::pieces`); of the latter, those filled on
/// the CPU from the piece's system copy (`crate::draw` `piece_constants`;
/// not copied, so in neither count of copies), and those still copied on
/// the card: of a piece a program was declared to write, with no scratch
/// memory.
pub(crate) static CARD_CONSTANTS: [std::sync::atomic::AtomicU64; 12] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// Whether a title buffer copy (`Step::Copy`) whose source bytes a
/// flight's shaders write is done on the card in queue order instead of
/// settling the submission (with the relay's exact mode).
///
/// At submission, if the flights' writes the copy's source meets are all
/// one host copy's (the source's own), the destination is a host copy too,
/// no flight writes the destination, and no other step of the submission
/// reads or writes the destination's bytes in title memory (or through
/// another copy): the source copy's range is brought up to date (around
/// what the flights' shaders write, as any refresh), the destination
/// copy's range too, and that range is declared written by this
/// submission, as a shader's write is. In the list's prelude the card then
/// copies the bytes from the source copy into the destination copy, behind
/// the flights (on the same host queue by its order, on the other by a
/// wait, [`meet`]). Title memory at the destination is not
/// written now: the flight's landing puts the bytes there, as for any
/// shader write, before anything that tells the title its work is done.
///
/// What could read the destination's stale title bytes meanwhile: our
/// refreshes of that copy (they leave declared ranges alone), of other
/// copies over those bytes and other steps reading them (they meet this
/// flight's declared write and wait for it, as for any shader write); the
/// title's CPU (the copy is GPU work: only after the fence, which waits for
/// the landing). Anything else keeps the old way: the submission settles
/// before its steps.
///
/// One run: 1.0 settle a frame began at such a copy (0.34 MB read on
/// average), each draining all flights in the air.
pub(crate) fn copy_late() -> bool {
    late()
}

/// Whether a refresh of a host copy over bytes another copy's shaders
/// write in a flight (`Step::Refresh`, the settle "a refresh of a copy over
/// bytes another copy's shaders write") is done without settling
/// (with the relay's exact mode).
///
/// The bytes the other copy's shaders write are closed to this copy's
/// refreshes ([`Closed`]: declared as this submission's, with nothing put
/// back from them when it lands), the refresh is done around them, and
/// ahead of the submission's lists the card copies them from that copy into
/// this one, behind the flights (on the same host queue by its order, on
/// the other by a wait, [`meet`]): on the card this copy
/// holds what the flight wrote, as it would after a settle. Where each such
/// byte is written by one other copy's flights and by none of this copy's
/// (in the air or in this submission), in any host copy but one in title
/// memory itself: one in the card's memory (its CPU side keeps what it had
/// there) or a window the card reads where the CPU writes it (in the PC's
/// memory, or mapped from the card's: in one run every such refresh was of a
/// 4 MiB window over 8-64-byte writes of other copies).
///
/// Exact: the copy's bytes there are the writing flight's, as after the
/// settle. Until this submission lands they stay closed, so no refresh puts
/// title memory's older bytes over them while its lists may read them, and
/// later submissions find them as the other copy's writes in the air (a
/// refresh of this copy over them is planned the same way again, or
/// settles; title memory read there waits for this flight). Nothing is put
/// back into title memory from them: the other copy's own flight landed
/// first and put the same bytes there, and a write of the title's CPU
/// there after that flight's fence is not overwritten. When this flight
/// lands the bytes open, title memory having changed there since the copy
/// took it, and the next refresh takes them.
///
/// Not chosen: refreshing around those bytes with no card copy, letting the
/// landing bring them. This submission's lists would read the copy's old
/// bytes there, not the flight's: inexact wherever they read them.
///
/// One run: 0.8 settle a frame began at such a refresh; another: 1.2, none taken
/// to the card while only copies in the card's memory were.
pub(crate) fn refresh_late() -> bool {
    late()
}

/// A copy between host copies on the card, ahead of a submission's lists:
/// from `src`'s buffer at `from` into `dst`'s at `to`, `len` bytes. Ahead
/// of all the lists, as the title buffer copies done on the CPU and the
/// refreshes are (their bytes go up before the lists).
struct CardCopy {
    src: std::sync::Arc<crate::shadow::Shadow>,
    from: u64,
    dst: std::sync::Arc<crate::shadow::Shadow>,
    to: u64,
    len: u64,
}

/// What a submission does on the card for a step instead of settling
/// ([`copy_late`], [`refresh_late`]), by the step's address.
enum Planned {
    /// A title buffer copy: from this copy into that one; its source
    /// (address, bytes); and other copies that hold destination bytes the
    /// submission refreshes, with the destination bytes each holds
    /// (address, end), copied into from the source too.
    Copy(
        std::sync::Arc<crate::shadow::Shadow>,
        std::sync::Arc<crate::shadow::Shadow>,
        usize,
        usize,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    ),
    /// A refresh: these ranges (address, end) from these copies after it.
    Refresh(Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>),
    /// A fill of upload memory ([`fill_late`]): from this copy (at this
    /// offset) into this scratch chunk (at that offset); its list in the
    /// submission and the title bytes it reads (from, to).
    Fill(std::sync::Arc<crate::shadow::Shadow>, ID3D12Resource, u64, u64, usize, usize, usize),
    /// A fill of upload memory ([`fill_late`]) that is done on the CPU as
    /// before, once the flights that write `[from, to)` have landed: they
    /// are waited for before the steps of its list (the list's index in
    /// the submission, from, to), not before the submission's.
    Wait(usize, usize, usize),
}

thread_local! {
    /// The card copies of the submission the thread prepares, sent in a
    /// list of their own right behind the send-up of host copies' changes
    /// and ahead of the submission's lists ([`Host::card_before`]).
    static CARD_COPIES: std::cell::RefCell<Vec<CardCopy>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The submitting thread's plan for the submission it prepares.
    static PLANNED: std::cell::RefCell<FastMap<usize, Planned>> =
        std::cell::RefCell::new(FastMap::default());
}

/// Whether the submission's plan takes `step` to the card.
fn planned(step: &Step) -> bool {
    PLANNED.with(|p| {
        let p = p.borrow();
        !p.is_empty() && p.contains_key(&(step as *const Step as usize))
    })
}

/// Since the last frame-rate line: title buffer copies done on the card
/// ([`copy_late`]), and their bytes; such copies left to the settle;
/// refreshes followed by card copies ([`refresh_late`]), and the bytes;
/// such refreshes left to the settle; steps taken off the plan after the
/// asking ([`recheck_plan`]), and the waits that made (microseconds); card
/// copies of a title buffer copy's bytes into other copies over its
/// destination; refreshes so followed of copies not in the card's memory.
static CARD_ORDER: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Since the last frame-rate line, [`recheck_plan`]: steps taken off the
/// plan by kind (a title buffer copy, a refresh, a fill) and why their
/// source counted as written under the flights' writes (`Shadow::stale_why`:
/// the memory not write-watched, the asking not covering it, a page of it
/// written since the copy took it), at `kind * 3 + why`.
static RECHECK: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// Per-heap submission watermark for [`materialize_heap_spans`].
struct HeapSubmittedState {
    frame: u64,
    snap_ptr: usize,
    opened: u64,
    /// `Arc::as_ptr(object) as usize -> object.events()` already queued into
    /// `open_uses` in `frame`, avoiding redundant `shadow::object_written`
    /// re-uploads on every submission while the same write lock stays open.
    seen_open: FastMap<usize, u64>,
}

/// Last materialized heap-span snapshot per `HostHeap::id()`.
/// Protected by `Host::submitted` during `materialize_heap_spans` and a
/// mutex so `forget_heap_spans` can prune dropped heaps from any thread.
static HEAP_SUBMITTED: std::sync::Mutex<Option<FastMap<u64, HeapSubmittedState>>> =
    std::sync::Mutex::new(None);

/// Removes `id` from `HEAP_SUBMITTED` when a `HostHeap` is dropped.
pub(crate) fn forget_heap_spans(id: u64) {
    if let Some(map) = HEAP_SUBMITTED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        map.remove(&id);
    }
}

/// Resolves any deferred `HeapPassTicket` handles from recording threads that
/// skipped blocking on `HEAP_PICKS` while another thread ran `heap_pass`.
/// Called before `Host::submitted` is locked so waiting on an in-flight heap
/// pass never stalls unrelated submissions.
fn resolve_pending_heap_spans(runs: &[&HostList]) {
    let mut pending: Vec<(usize, u64, u64, std::sync::Arc<crate::descriptor::host::HeapPassTicket>)> = Vec::new();
    for (idx, list) in runs.iter().enumerate() {
        let d = list.deferred();
        if !d.pending_heap_spans.is_empty() {
            for (heap_id, frame, ticket) in &d.pending_heap_spans {
                pending.push((idx, *heap_id, *frame, ticket.clone()));
            }
        }
    }
    if pending.is_empty() {
        return;
    }
    let _zone = larp_tracy::zone!("heap_pass: wait at submit");
    for (idx, heap_id, frame, ticket) in pending {
        match ticket.wait() {
            Some(spans) => {
                let mut d = runs[idx].deferred();
                if let Some(pos) = d
                    .pending_heap_spans
                    .iter()
                    .position(|(_, _, t)| std::sync::Arc::ptr_eq(t, &ticket))
                {
                    d.pending_heap_spans.swap_remove(pos);
                    d.heap_spans.push((heap_id, frame, spans));
                }
            }
            None => fail(format_args!(
                "heap pass for heap {heap_id} frame {frame} aborted before publishing spans"
            )),
        }
    }
}

/// Materializes deferred heap-span refreshes and open uploaded-object uses
/// onto the first submitting list that carries each unique `(heap_id, frame,
/// snapshot)` in actual GPU submission order (`Host::submit`).
///
/// Every list that used the heap still holds its `HeapSpans` `Arc` in
/// `Deferred::heap_spans` until that list's GPU submission lands, keeping all
/// referenced shadows alive without paying 6,400 per-list `copies_held`
/// inserts/drops or duplicate `shadow::object_written` uploads.
fn materialize_heap_spans(runs: &[&HostList]) {
    let mut attached: Vec<(usize, u64, u64, crate::descriptor::host::HeapSpans)> = Vec::new();
    for (idx, list) in runs.iter().enumerate() {
        let d = list.deferred();
        if !d.heap_spans.is_empty() {
            for (heap_id, frame, snap) in &d.heap_spans {
                attached.push((idx, *heap_id, *frame, snap.clone()));
            }
        }
    }
    if attached.is_empty() {
        return;
    }
    let now_opened = crate::bufobj::opened();
    // Decide which `(list_idx, snap, do_refreshes, open_indices)` entries need
    // materialization under `HEAP_SUBMITTED`, then release the lock before
    // acquiring `list.deferred()` in `attach_heap_spans_submit`.
    let mut work: Vec<(usize, crate::descriptor::host::HeapSpans, bool, Vec<u32>)> = Vec::new();
    {
        let mut guard = HEAP_SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(FastMap::default);
        for (idx, heap_id, frame, snap) in attached {
            let snap_ptr = std::sync::Arc::as_ptr(&snap) as usize;
            let (do_refreshes, check_open, use_dedup) = match map.get_mut(&heap_id) {
                Some(state) if frame == state.frame && snap_ptr == state.snap_ptr => {
                    if state.opened == now_opened {
                        (false, false, true)
                    } else {
                        state.opened = now_opened;
                        (false, true, true)
                    }
                }
                Some(state) if frame < state.frame => {
                    // Out-of-order list from an older frame: materialize on
                    // this list without regressing the newer frame's watermark.
                    (true, true, false)
                }
                Some(state) => {
                    if frame > state.frame {
                        state.seen_open.clear();
                    }
                    state.frame = frame;
                    state.snap_ptr = snap_ptr;
                    state.opened = now_opened;
                    (true, true, true)
                }
                None => {
                    map.insert(
                        heap_id,
                        HeapSubmittedState {
                            frame,
                            snap_ptr,
                            opened: now_opened,
                            seen_open: FastMap::default(),
                        },
                    );
                    (true, true, true)
                }
            };
            if !do_refreshes && !check_open {
                continue;
            }
            let mut open_indices: Vec<u32> = Vec::new();
            if check_open && !snap.objects.is_empty() {
                let mut seen_open = if use_dedup {
                    map.get_mut(&heap_id).map(|s| &mut s.seen_open)
                } else {
                    None
                };
                for &span_idx in snap.objects.iter() {
                    let (shadow, _, _) = &snap.all[span_idx as usize];
                    if let Some(object) = shadow.uploaded_object()
                        && object.lock_open()
                    {
                        let emit = match &mut seen_open {
                            Some(seen) => {
                                let key = std::sync::Arc::as_ptr(object) as usize;
                                let ev = object.events();
                                seen.insert(key, ev) != Some(ev)
                            }
                            None => true,
                        };
                        if emit {
                            open_indices.push(span_idx);
                        }
                    }
                }
            }
            if do_refreshes || !open_indices.is_empty() {
                work.push((idx, snap, do_refreshes, open_indices));
            }
        }
    }
    for (idx, snap, do_refreshes, open_indices) in work {
        runs[idx].attach_heap_spans_submit(&snap, do_refreshes, &open_indices);
    }
}

/// Before a submission sent ahead is checked against the flights: which of
/// its steps the card can do in queue order instead ([`copy_late`],
/// [`refresh_late`]); and, with [`fill_late`], counts its fills that meet
/// a flight's writes now.
fn plan_card_order(runs: &[&HostList]) {
    let _zone = larp_tracy::zone!("plan_card_order");
    use std::sync::Arc;
    PLANNED.with(|p| p.borrow_mut().clear());
    CARD_COPIES.with(|c| c.borrow_mut().clear());
    if !(copy_late() || refresh_late() || fill_late()) {
        return;
    }
    // The card copies go in a list of the card's own work.
    let card = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    let (written, by_copy, owners) = {
        let line = line();
        if line.written.is_empty() {
            return;
        }
        let mut owners: Vec<(usize, Arc<crate::shadow::Shadow>)> = Vec::new();
        for item in &line.line {
            if let Late::Run(flight) = item {
                // (Closed ranges count as the copy's they came from.)
                for shadow in flight.back.iter().map(|(s, _)| s).chain(flight.closed.iter().map(|(_, _, from)| from)) {
                    let key = Arc::as_ptr(shadow) as usize;
                    if !owners.iter().any(|o| o.0 == key) {
                        owners.push((key, shadow.clone()));
                    }
                }
            }
        }
        (line.written.clone(), line.by_copy.clone(), owners)
    };
    let any_written = |from: usize, to: usize| touches(&written, from, to);
    // The steps, one list after another: (list, step address, kind, the
    // title bytes it touches, the copy it names). Kinds: 0 copy (and its
    // source second), 1 fill, 2 refresh, 3 other reads, 4 shader writes,
    // 5 a step that may write title memory anywhere.
    struct Item {
        list: usize,
        at: usize,
        kind: u8,
        from: usize,
        to: usize,
        src: usize,
        shadow: Option<Arc<crate::shadow::Shadow>>,
    }
    let mut items: Vec<Item> = Vec::new();
    for (i, list) in runs.iter().enumerate() {
        for step in &list.deferred().copies {
            let at = step as *const Step as usize;
            let item = |kind, from, len, src, shadow| Item { list: i, at, kind, from, to: from + len, src, shadow };
            items.push(match step {
                &Step::Copy(dst, src, len, _) => item(0, dst, len, src, None),
                &Step::Fill(dst, src, len, _) => item(1, src, len, dst, None),
                Step::Refresh(shadow, address, len, _) => item(2, *address, *len, 0, Some(shadow.clone())),
                Step::Exact(shadow, address, len, _) => item(3, *address, *len, 0, Some(shadow.clone())),
                &Step::HostRead(src, len, _) => item(3, src, len, 0, None),
                Step::GpuWrite(shadow, address, len) => item(4, *address, *len, 0, Some(shadow.clone())),
                Step::Run(_) => item(5, 0, 0, 0, None),
                Step::Host(_) => continue,
            });
        }
    }
    // The ranges each copy's shaders write in this submission (`GpuWrite`
    // steps), by copy, as (list, from, to): asked for each fill and each
    // refresh below, where a search of all the steps cost 1.9% of the
    // submitting thread (a run's profile, `plan_card_order`'s `any`).
    let mut gpu_writes: FastMap<usize, Vec<(usize, usize, usize)>> = FastMap::default();
    for t in items.iter().filter(|t| t.kind == 4) {
        if let Some(c) = &t.shadow {
            gpu_writes.entry(Arc::as_ptr(c) as usize).or_default().push((t.list, t.from, t.to));
        }
    }
    let shaders_write = |copy: usize, before_list: usize, from: usize, to: usize| {
        gpu_writes.get(&copy).is_some_and(|w| w.iter().any(|&(l, a, b)| l < before_list && a < to && from < b))
    };
    // A step that may write title memory anywhere settles the submission
    // whatever is planned.
    if items.iter().any(|t| t.kind == 5) {
        return;
    }
    if fill_late() {
        let met = items.iter().filter(|t| t.kind == 1 && any_written(t.from, t.to)).count();
        FILL_LATE[3].fetch_add(met as u64, Ordering::Relaxed);
    }
    let one_owner = |from: usize, to: usize| -> Option<usize> {
        let mut owners = by_copy.iter().filter(|&&(_, a, b)| a < to && from < b).map(|&(o, _, _)| o);
        let first = owners.next()?;
        owners.all(|o| o == first).then_some(first)
    };
    // (Not the fed heap: the layer puts no copy of its own into it.)
    let usable = |c: &crate::shadow::Shadow, from: usize, len: usize| {
        !c.writes_stay() && c.offset_in(from as u64).is_some() && c.left(from as u64) >= len as u64
    };
    let key = |c: &Arc<crate::shadow::Shadow>| Arc::as_ptr(c) as usize;
    // Reuse `PLANNED`'s allocation (cleared at the top of `plan_card_order`).
    let mut plan: FastMap<usize, Planned> = PLANNED.with(|p| std::mem::take(&mut *p.borrow_mut()));
    // The buffers the card copies read and write: one list does them all,
    // and a buffer is not both (each stays in one state there).
    let mut reads: Vec<usize> = Vec::new();
    let mut writes: Vec<usize> = Vec::new();
    fn take(reads: &mut Vec<usize>, writes: &mut Vec<usize>, from: &[usize], to: usize) -> bool {
        if from.iter().any(|f| writes.contains(f) || *f == to) || reads.contains(&to) {
            return false;
        }
        reads.extend(from.iter().copied());
        writes.push(to);
        true
    }
    for (n, t) in items.iter().enumerate() {
        match t.kind {
            1 if fill_late() => {
                let (src, len, dst) = (t.from, t.to - t.from, t.src);
                if !any_written(src, src + len) {
                    continue;
                }
                if let Some(owner) = one_owner(src, src + len)
                    && let Some(shadow) = crate::shadow::find(src as u64, len as u64)
                    && key(&shadow) == owner
                    && usable(&shadow, src, len)
                    && let Some(from) = shadow.offset_in(src as u64)
                    && let Some((chunk, at)) = runs[t.list].fill_chunk(dst, len)
                    // The prelude runs after the submission's lists before
                    // this one: none of them may write the bytes (the fill
                    // on the CPU takes them as they were before all lists).
                    && !shaders_write(owner, t.list, src, src + len)
                {
                    plan.insert(t.at, Planned::Fill(shadow, chunk, at, from, t.list, src, src + len));
                } else {
                    plan.insert(t.at, Planned::Wait(t.list, src, src + len));
                }
            }
            0 if copy_late() && card => {
                let (dst, src, len) = (t.from, t.src, t.to - t.from);
                if !any_written(src, src + len) && !any_written(dst, dst + len) {
                    continue;
                }
                let why: Result<Planned, &str> = (|| {
                    if touches(&written, dst, dst + len) {
                        return Err("flights write its destination");
                    }
                    let source = crate::shadow::find(src as u64, len as u64).ok_or("no host copy of its source")?;
                    let dest = crate::shadow::find(dst as u64, len as u64).ok_or("no host copy of its destination")?;
                    if !usable(&source, src, len) || !usable(&dest, dst, len) || key(&source) == key(&dest) {
                        return Err("the fed heap's copy, too short, or the same copy");
                    }
                    if by_copy.iter().any(|&(o, a, b)| a < src + len && src < b && o != key(&source)) {
                        return Err("another copy's shaders write its source");
                    }
                    // The other steps over the destination's bytes. One before
                    // the copy that reads them reads title memory as it was
                    // before the copy, as on the CPU (title memory is not
                    // written now). A refresh after it of another copy that
                    // holds them gets them from the source on the card too
                    // (the copy on the CPU would have put them into title
                    // memory before that refresh read it); anything else
                    // after it that reads them, and anything that writes
                    // them, keeps the settle.
                    let mut extra: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
                    for (m, u) in items.iter().enumerate() {
                        if m == n {
                            continue;
                        }
                        if m > n && u.kind == 0 && u.src < dst + len && dst < u.src + (u.to - u.from) {
                            return Err("another title buffer copy after it reads its destination");
                        }
                        if !(u.from < dst + len && dst < u.to) {
                            continue;
                        }
                        match (u.kind, &u.shadow) {
                            (2 | 4, Some(c)) if key(c) == key(&dest) => {}
                            // (Not a fill the plan may take to the card: that
                            // reads a copy's buffer after the card copies.)
                            (1, _) if m < n && !(fill_late() && any_written(u.from, u.to)) => {}
                            (2 | 3, _) if m < n => {}
                            (2, Some(c)) => {
                                if key(c) == key(&source) {
                                    return Err("its source's copy holds its destination's bytes");
                                }
                                if extra.iter().any(|e| key(&e.0) == key(c)) {
                                    continue;
                                }
                                // All the destination's bytes the copy holds.
                                let (start, n) = c.span();
                                let (a, b) = (dst.max(start as usize), (dst + len).min((start + n) as usize));
                                if a >= b || !usable(c, a, b - a) {
                                    return Err("another copy over its destination is the fed heap's, or too short");
                                }
                                extra.push((c.clone(), a, b));
                            }
                            (4, _) => return Err("another copy's shaders write its destination in this submission"),
                            (0, _) => return Err("another title buffer copy writes its destination"),
                            (1, _) => return Err("a fill after it reads its destination"),
                            (3, _) => return Err("a texture, a read on the CPU or an exact refresh after it reads its destination"),
                            _ => return Err("another step of the submission touches its destination"),
                        }
                    }
                    // One list does the card copies: the source is read
                    // there, each destination written, none both.
                    let tos: Vec<usize> = std::iter::once(key(&dest)).chain(extra.iter().map(|e| key(&e.0))).collect();
                    if tos.iter().any(|&to| to == key(&source) || reads.contains(&to)) || writes.contains(&key(&source)) {
                        return Err("its copies meet another card copy of the list");
                    }
                    for &to in &tos {
                        take(&mut reads, &mut writes, &[key(&source)], to);
                    }
                    Ok(Planned::Copy(source, dest, src, len, extra))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_copy(runs[t.list], dst, src, len, &by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[2].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            2 if refresh_late() && card => {
                let Some(copy) = &t.shadow else { continue };
                let (from, to) = (t.from, t.to);
                let mine = key(copy);
                if !touches_other(&written, &by_copy, mine, from, to) {
                    continue;
                }
                let why: Result<Planned, &str> = (|| {
                    // Any host copy: in the card's memory (the CPU's side
                    // stays as the refresh leaves it), or one the card reads
                    // where the CPU writes it (a window in the PC's memory or
                    // mapped from the card's): either way the bytes are
                    // closed to its refreshes until this flight lands, so the
                    // CPU writes nothing there that the card copy wrote.
                    let mut pieces = Vec::new();
                    let mut sources = Vec::new();
                    for &(o, a, b) in by_copy.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                        let (a, b) = (a.max(from), b.min(to));
                        if o == 0 {
                            return Err("a read-back writes those bytes");
                        }
                        if by_copy.iter().any(|&(p, c, d)| p != o && c < b && a < d) {
                            return Err("two copies' shaders write the same bytes");
                        }
                        let source = owners.iter().find(|w| w.0 == o).map(|w| w.1.clone()).ok_or("the writing flight is being landed")?;
                        if !usable(&source, a, b - a) || !usable(copy, a, b - a) {
                            return Err("the fed heap's copy, or too short");
                        }
                        if shaders_write(mine, usize::MAX, a, b) {
                            return Err("its own shaders write those bytes in this submission");
                        }
                        sources.push(o);
                        pieces.push((source, a, b));
                    }
                    if !take(&mut reads, &mut writes, &sources, mine) {
                        return Err("its copies meet another card copy of the list");
                    }
                    Ok(Planned::Refresh(pieces))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_refresh(copy, from, to, &by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[5].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            _ => {}
        }
    }
    PLANNED.with(|p| *p.borrow_mut() = plan);
}

/// After the submission's write-watch asking: takes off the plan
/// ([`plan_card_order`]) each step whose source copy the title wrote under
/// the flights' declared writes since the copy took it
/// (`Shadow::stale_why`): on the card that copy holds older bytes
/// there than title memory where the flights' shaders write nothing, and
/// the card would copy those. A fill so taken off is done on the CPU once
/// its flights have landed (`Planned::Wait`); whether a copy or a refresh
/// was taken off (the submission may then be blocked).
fn recheck_plan() -> bool {
    // Whether the source piece `[a, a + n)` of `w` still holds bytes the
    // title changed after the copy took them (`kind`: 0 a copy, 1 a
    // refresh, 2 a fill; counted in `RECHECK`).
    let stale = |w: &crate::shadow::Shadow, a: usize, n: usize, kind: usize| -> bool {
        let Some(why) = w.stale_why(a, n) else {
            return false;
        };
        RECHECK[kind * 3 + why].fetch_add(1, Ordering::Relaxed);
        true
    };
    PLANNED.with(|p| {
        let mut p = p.borrow_mut();
        let before = p.len();
        let mut waits = Vec::new();
        p.retain(|at, planned| match planned {
            Planned::Copy(source, _, src, len, _) => !stale(source, *src, *len, 0),
            &mut Planned::Fill(ref shadow, _, _, _, list, from, to) => {
                if stale(shadow, from, to - from, 2) {
                    // On the CPU after all, once its flights have landed.
                    waits.push((*at, Planned::Wait(list, from, to)));
                    return false;
                }
                true
            }
            // Each piece looked at (and counted), not only up to the first
            // stale one.
            Planned::Refresh(pieces) => !pieces.iter().fold(false, |any, (w, a, b)| stale(w, *a, b - a, 1) || any),
            Planned::Wait(..) => true,
        });
        let dropped = before - p.len();
        CARD_ORDER[6].fetch_add(dropped as u64, Ordering::Relaxed);
        p.extend(waits);
        before > p.len()
    })
}

/// Diagnostics: a title buffer copy whose bytes flights write, said for
/// the first 24 (destination, source, bytes): the copies on both sides,
/// whose writes it meets, the pipelines its list binds, and why it is not
/// done on the card if it is not.
#[cfg(feature = "diagnostics")]
fn say_blocked_copy(list: &HostList, dst: usize, src: usize, len: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(dst, src, len)) {
            return;
        }
        said.push((dst, src, len));
    }
    let span = |at: usize| crate::shadow::find(at as u64, len as u64).map(|c| {
        let (a, n) = c.span();
        format!("{a:#x}+{n:#x}{}", if c.carded() { " on the card" } else { "" })
    });
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < src + len && src < b || a < dst + len && dst < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    let pipelines: Vec<String> = list.pipelines.lock().unwrap_or_else(|e| e.into_inner()).iter().take(4).cloned().collect();
    tracing::debug!(
        dst = format_args!("{dst:#x}"),
        src = format_args!("{src:#x}"),
        len,
        source = ?span(src),
        destination = ?span(dst),
        met = ?met,
        pipelines = ?pipelines,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a title buffer copy reads or writes bytes flights' shaders write (the first 24)"
    );
}

/// Diagnostics: as [`say_blocked_copy`], for a refresh over bytes another
/// copy's shaders write (the first 24 copies and ranges).
#[cfg(feature = "diagnostics")]
fn say_blocked_refresh(copy: &crate::shadow::Shadow, from: usize, to: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());
    let (start, n) = copy.span();
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(start, from, to)) {
            return;
        }
        said.push((start, from, to));
    }
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    tracing::debug!(
        copy = format_args!("{start:#x}+{n:#x}{}", if copy.carded() { " on the card" } else { "" }),
        id = format_args!("{:#x}", copy as *const _ as usize),
        range = format_args!("{from:#x}..{to:#x}"),
        met = ?met,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a refresh meets bytes another copy's shaders write (the first 24)"
    );
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// Whether `[from, to)` of `copy` overlaps an in-flight write belonging to
/// another host copy or to a read-back (`owner == 0`).
fn touches_other(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    copy: usize,
    from: usize,
    to: usize,
) -> bool {
    touches(written, from, to)
        && by_copy
            .iter()
            .any(|&(owner, a, b)| owner != copy && a < to && b > from)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// `(owner, from, to)` ranges joined per `owner` where they overlap or touch.
fn join_copy_ranges(
    ranges: &mut Vec<(usize, usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize, usize)>,
) {
    ranges.extend(more.into_iter().filter(|r| r.1 < r.2));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(ranges.len());
    for &(owner, from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if last.0 == owner && from <= last.2 => last.2 = last.2.max(to),
            _ => out.push((owner, from, to)),
        }
    }
    *ranges = out;
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures, or
/// another host copy over the same bytes) and runs steps of ours that may
/// read or write it anywhere; what the flights write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let _zone = larp_tracy::zone!("late_blocked");
    let (written, by_copy) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), line.by_copy.clone())
    };
    blocked_by(&written, &by_copy, runs, true)
}

/// [`blocked_by`] over one slice of steps against `written` (joined) and
/// `by_copy` (per owner): `(reason,
/// read_stat)`, with `WHY_RUN` taking precedence over an earlier `WHY_READ`.
/// Merges #191 (aliased refreshes, read-backs, late writes) and #207
/// (`Step::HostRead`, run-first ordering).
fn blocked_by_steps<'a>(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    steps: impl IntoIterator<Item = &'a Step>,
) -> Option<(usize, Option<usize>)> {
    if written.is_empty() {
        return None;
    }
    let any_written = |from: usize, to: usize| touches(written, from, to);
    let mut read_stat: Option<Option<usize>> = None;
    for step in steps {
        match step {
            &Step::Copy(dst, src, len, _) => {
                // Done on the card in queue order ([`copy_late`]).
                if planned(step) {
                    continue;
                }
                if read_stat.is_none() && (any_written(src, src + len) || any_written(dst, dst + len)) {
                    read_stat = Some(Some(15));
                }
            }
            &Step::Fill(_, src, len, _) => {
                // Done on the card in the list's prelude ([`fill_late`]).
                if read_stat.is_none() && !planned(step) && any_written(src, src + len) {
                    read_stat = Some(Some(16));
                }
            }
            &Step::HostRead(src, len, _) => {
                if read_stat.is_none() && any_written(src, src + len) {
                    read_stat = Some(Some(16));
                }
            }
            Step::Refresh(shadow, address, len, _) => {
                if read_stat.is_none() && !planned(step) {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read_stat = Some(Some(17));
                    }
                }
            }
            // A refresh of exactly a range reads title memory as a refresh does.
            Step::Exact(shadow, address, len, _) => {
                if read_stat.is_none() {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read_stat = Some(Some(17));
                    }
                }
            }
            Step::Run(_) => return Some((WHY_RUN, None)),
            Step::GpuWrite(..) | Step::Host(_) => {}
        }
    }
    read_stat.map(|stat| (WHY_READ, stat))
}

/// [`late_blocked`] against `written` (joined) and `by_copy` (per owner);
/// `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    runs: &[&HostList],
    count: bool,
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    let mut read_stat: Option<Option<usize>> = None;
    for list in runs {
        let deferred = list.deferred();
        if let Some((why, stat)) = blocked_by_steps(written, by_copy, &deferred.copies) {
            if why == WHY_RUN {
                return Some(WHY_RUN);
            }
            if read_stat.is_none() {
                read_stat = Some(stat);
            }
        }
    }
    if let Some(stat) = read_stat {
        if count
            && let Some(slot) = stat
        {
            LATE_STATS[slot].fetch_add(1, Ordering::Relaxed);
        }
        return Some(WHY_READ);
    }
    None
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> bool {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            // A range brought up to date exactly by the engine's size
            // (`Step::Exact`) leaves what shaders may be writing alone just
            // as a plain refresh does.
            let refreshed = match step {
                Step::Refresh(shadow, address, len, _) => Some((shadow, address, len)),
                Step::Exact(shadow, address, len, _) => Some((shadow, address, len)),
                _ => None,
            };
            if let Some((shadow, address, len)) = refreshed
                && shadow.writes_pending()
            {
                match spans.iter_mut().find(|s| Arc::ptr_eq(&s.0, shadow)) {
                    Some(s) => (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len)),
                    None => spans.push((shadow.clone(), *address, *address + *len)),
                }
            }
        }
    }
    // The title's bytes are put in beside the flights' writes; a settle is
    // still due where that could not be done. At most this many changed
    // runs go up to copies in the card's memory, each a copy of its own
    // there.
    let mut runs_left = 512;
    spans.iter().any(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left))
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind the
/// write's mark (the fence signal behind the list that holds the write,
/// [`Sent`]'s `writes`), which is the order the wait asks for; on the
/// flight's own host queue that is the queue's order, on the other a wait
/// for that value of the flight's queue's fence. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again. If it is met: per
/// host queue (`crate::queues`) the fence value it waits behind (0: none).
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    late_met_inner(wait, true)
}

fn late_met_inner(wait: &crate::list::ValueWait, allow_settle: bool) -> Option<[u64; 2]> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return None;
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed, which
        // the card has run.)
        // A write of a flight in the air counts from its own mark: the value
        // of the flight's host queue fence signalled behind the list that
        // holds it, which is the flight's own fence unless that list ends
        // at the write.
        let mut flight = None;
        let writes = line.in_hand.iter().map(|(at, what, n)| (None, at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Run(f) => {
                flight = Some((f.queue, f.fence));
                None
            }
            Late::Write(at, what, n, mark) => Some((flight.map(|(q, f)| (q, f, *mark)), at, what, n)),
            Late::Signal(..) => None,
        }));
        for (by, at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    // Apply the same predicate as for the word in guest memory.
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        let mut after = [0; 2];
                        if let Some((queue, fence, mark)) = by {
                            after[queue] = if mark == 0 { fence } else { mark.min(fence) };
                            crate::queues::met_at(mark != 0 && mark < fence);
                        }
                        return Some(after);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure || !allow_settle {
            return None;
        }
    }
    settle_now(WHY_VALUE);
    wait.met().then_some([0; 2])
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let locking = crate::submitzones::within(crate::submitzones::Kind::Lock);
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    drop(locking);
    host.settle(&mut submitted, why);
}

/// [`settle_now`] for a fence the title blocks on.
pub(crate) fn settle_for_fence() {
    crate::queue::drain_submit_line();
    settle_now(WHY_FENCE);
}

/// [`settle_now`] for a queue the title suspends (`crate::queue`): drain
/// queued async submissions first, then settle host flights so the queue is
/// idle when the call returns.
pub(crate) fn settle_for_suspend() {
    crate::queue::drain_submit_line();
    settle_now(WHY_SYNC);
}

/// Since the last frame-rate line, with [`late`]: the most host lists
/// waiting in [`Line::landed`] at once, and the longest time in
/// microseconds from a flight's landing to the reset of its lists.
static LAND_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The lander ([`late`]): resets the host lists of landed flights and keeps
/// them for reuse, as a queue does for the lists it ran
/// (`crate::list::recycle`: descriptor slots, scratch chunks, allocator
/// leases, each behind a lock of its own). A thread of its own, so that a
/// wait elsewhere (the helper's for the card or for a queue's release)
/// never leaves landed lists piling up with what they hold. It waits only
/// on the line's lock and [`LINE_LANDED`], and takes the whole list at
/// once; it is the only thread that takes from it, so nothing is given
/// back twice. No one waits for the list to drain: the count of lists in
/// the air ([`LATE_MOST`]) leaves landed lists out. It never ends; the
/// process ends it.
fn lander() {
    if !crate::perf_flags::opt_async_reset() {
        frame_thread();
    } else {
        background_thread();
    }
    loop {
        let landed = {
            let mut line = line();
            while line.landed.is_empty() {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::take(&mut line.landed)
        };
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Land);
        for (at, lists, order) in landed {
            crate::list::recycle(lists, &order);
            LAND_STATS[1].fetch_max(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
}

/// The thread that looks at what queues hold once something was landed
/// away from a queue's own calls ([`late`]; it takes locks a waiter may
/// hold). It never ends; the process ends it.
fn late_helper() {
    frame_thread();
    loop {
        {
            let mut line = line();
            while !line.poke {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            line.poke = false;
        }
        let _zone = larp_tracy::zone!("queues looked at after a landing");
        crate::queue::release_held(false, crate::queue::Releaser::Helper);
    }
}

/// Starts the threads of [`late`], once: the one that looks at what
/// queues hold, the lander, and the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "submissions: no thread to look at what queues hold once flights land");
        }
        // Without it landed lists would never come back for reuse.
        if let Err(e) = std::thread::Builder::new().name("larp-land".into()).spawn(lander) {
            fail(format_args!("no thread to reset the lists of landed submissions: {e}"));
        }
        tracing::debug!("submissions: sent to the card without a wait for each, landed by a thread of their own");
        // Without it nothing would ever land.
        if let Err(e) = std::thread::Builder::new().name("larp-relay".into()).spawn(relay_worker) {
            fail(format_args!("no thread to land submissions sent ahead: {e}"));
        }
    });
}

/// With [`late`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    if line.line.iter().any(|item| matches!(item, Late::Run(f) if f.queue == crate::queues::COMPUTE)) {
        crate::queues::settled();
    }
    let was_working = working(false);
    let zone = crate::submitzones::within(crate::submitzones::Kind::Landings);
    let waiting = std::time::Instant::now();
    let noted = crate::stall::doing(crate::stall::Doing::LineWait, why as u64);
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(noted);
    drop(line);
    drop(zone);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    present::hitch_add(present::HITCH_GPU_WAIT, us);
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`late`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
}

/// The thread that lands flights ([`late`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists is left to [`lander`], looking at what queues hold to
/// [`late_helper`].
fn relay_worker() {
    frame_thread();
    let Some(host) = host() else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::own_thread();
    // Its merges spread over threads are counted apart from the submitting
    // thread's refreshes and snapshots.
    crate::shadow::wide_behind();
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<(usize, u64)>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some((flight.queue, flight.fence)),
                        _ => None,
                    })
                    .collect();
                // SAFETY: plain queries.
                let completed = host.fences.each_ref().map(|f| unsafe { f.GetCompletedValue() });
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or((crate::queues::GRAPHICS, 0)));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes, _) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err((queue, target)) => {
                let waiting = std::time::Instant::now();
                // SAFETY: the flight's queue's fence and this thread's event.
                let waited = unsafe {
                    host.fences[queue].SetEventOnCompletion(target, event).map(|()| {
                        wait_card(event, "the relay");
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`late`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
fn relay_hand_back(back: &[Declared]) {
    let _zone = larp_tracy::zone!("relay: hand back what shaders wrote");
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let mut written = 0;
        for (at, n) in found {
            written += shadow.relay_merge(at, n, &mut now, &mut title);
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
        let _ = (from, to);
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::debug!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles, {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         another copy {:.1}), a step of ours {:.1}, lists in the air {:.1}, \
         a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        s[WHY_MOST],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let most = LAND_STATS[0].swap(0, Ordering::Relaxed);
        let longest = LAND_STATS[1].swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let r = crate::queue::release_waited().map(|us| us as f64 / 1000.0 / frames);
        tracing::debug!(
            "landed lists: at most {most} waiting at once for their reset, {longest:.2} ms the longest from a landing to its reset; \
             waiting to look at what queues hold, per frame: the title's queue calls {:.2} ms, its presents {:.2}, \
             fence signals {:.2}, the thread that looks after a landing {:.2}, the memory value watcher {:.2}",
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
        );
    }
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::debug!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_FENCE],
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let r: Vec<u64> = READ_SETTLES.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        let n = r[0].max(1) as f64;
        tracing::debug!(
            "settles for title memory read per frame (with the relay): {:.1}, each {:.1} ms; flights in the air when \
             one began {:.1}, still in the air when it ended {:.1} (the card kept busy behind it), {:.1} of them \
             left nothing in the air (the card idle until the next submission is prepared); {:.1} ms of the \
             relay's waits for fetches of card copies' pieces ended inside them (a fetch runs behind every flight \
             sent before it, so pieces come down inside their own flight where they can); \
             of the settling submissions' steps, {:.0} of {:.0} came before the first one the flights block (those \
             could be done while waiting); settles for the sweep (at least {} ms apart): {:.2} a frame, {:.1} \
             ms a frame",
            r[0] as f64 / frames,
            r[3] as f64 / 1e3 / n,
            r[1] as f64 / n,
            r[2] as f64 / n,
            r[5] as f64 / frames,
            r[4] as f64 / 1e3 / frames,
            r[8] as f64 / n,
            r[9] as f64 / n,
            SWEEP_SETTLE_MS,
            r[6] as f64 / frames,
            r[7] as f64 / 1e3 / frames,
        );
        let l: Vec<u64> = FILL_LATE.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  fills of upload memory that met flights' writes when their submission began, per frame \
             (on: {}): {:.1}; done on the card in their list's prelude {:.1} ({:.3} MB, in {:.1} \
             lists' preludes, each a barrier that waits for the work before it, the copies and a barrier for the \
             scratch); the others on the CPU after the flights they meet: before their list's steps {:.1} waits \
             ({:.1} ms), the rest found those flights landed by then",
            u8::from(fill_late()),
            l[3] as f64 / frames,
            l[0] as f64 / frames,
            l[4] as f64 / 1e6 / frames,
            l[5] as f64 / frames,
            l[1] as f64 / frames,
            l[2] as f64 / 1e3 / frames,
        );
        tracing::debug!(
            "  tables' constant views in the fed graphics heap, read in the heap view with no copy: {:.1} a frame",
            CONSTANTS_IN_PLACE.swap(0, Ordering::Relaxed) as f64 / frames,
        );
        let c: Vec<f64> = CARD_CONSTANTS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "  constant views of bytes in a buffer on the card, a frame: tables' views of what flights write {:.1} \
             bound where they are, {:.1} copied on the card for not lying on 256 bytes, {:.1} for the view's room; \
             of memory the GPU owns {:.1} bound where they are, {:.1} copied for not lying on 256 bytes, {:.1} for \
             the view's room; root views of memory the GPU owns not on 256 bytes, copied {:.1}; of the tables' \
             views not on 256 bytes of their host buffer, {:.1} at a title address on 256 bytes, {:.1} inside a \
             piece: {:.1} filled on the CPU from its system copy (no copy), and copied on the card {:.1} of a \
             piece a program was declared to write, {:.1} with no scratch memory (a copy on the card is three \
             legacy barrier calls and ends an open render pass)",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11],
        );
        let w: Vec<f64> = WIDE_REFRESH.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        let lw: Vec<f64> = crate::watch::LOCK_WAITS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        tracing::debug!(
            "the refreshes spread over threads per frame: {:.1} flushes, {:.1} ms of wall time, \
             {:.0} jobs (a copy each) of {:.1} ms in all (so {:.1} threads at once on average), the longest job of each \
             flush {:.1} ms summed, the submitting thread in jobs itself {:.1} ms (it stood {:.1} ms waiting for the \
             others); waits for the guards' lock {:.1} ms ({:.0} of 0.1 ms or more), for the write-watch journal's {:.1} \
             ms ({:.0}), all threads",
            w[0] / frames,
            w[1] / 1e3 / frames,
            w[2] / frames,
            w[3] / 1e3 / frames,
            w[3] / w[1].max(1.0),
            w[4] / 1e3 / frames,
            w[5] / 1e3 / frames,
            (w[1] - w[5]).max(0.0) / 1e3 / frames,
            lw[0] / 1e3 / frames,
            lw[2] / frames,
            lw[1] / 1e3 / frames,
            lw[3] / frames,
        );
        let p = crate::shadow::wide_stats().map(|v| v as f64);
        let notes = crate::stall::notes();
        tracing::debug!(
            "  the threads kept for work spread over threads, per frame: calls from the submitting side {:.1}, {:.1} ms \
             of wall time, {:.1} ms of it waiting for the kept threads after its own jobs; calls from the thread that \
             lands flights {:.1}, {:.1} ms, {:.1} ms waiting; jobs of another call run by a caller {:.1}; the stall \
             diagnostic's notes {:.0} and lock takers noted {:.0}",
            p[0] / frames,
            p[1] / 1e3 / frames,
            p[2] / 1e3 / frames,
            p[3] / frames,
            p[4] / 1e3 / frames,
            p[5] / 1e3 / frames,
            p[6] / frames,
            notes[0] as f64 / frames,
            notes[1] as f64 / frames,
        );
        let g = crate::shadow::gaps_stats().map(|v| v as f64);
        tracing::debug!(
            "  refreshes around ranges shaders of flights in the air may be writing, per frame: {:.0}, in {:.0} gaps",
            g[0] / frames,
            g[1] / frames,
        );
        let d = crate::shadow::snap_stats().map(|v| v as f64);
        tracing::debug!(
            "  shader-written ranges declared per frame: {:.0} declarations (their time: the phase \
             \"submission: shader-written ranges declared\"; {:.1} ms waiting for the copy's declared ranges' lock, {:.1} for the flights' counts', {:.1} for the snapshot's), each finding {:.1} \
             declared ranges and {:.1} flights' counted ranges in its copy on average; {:.0} found the snapshot's memory \
             without its lock, {:.1} snapshot buffers made ({:.1} ms); {:.1} MB noted for snapshots, taken in {:.1} \
             takings of {:.1} ms",
            d[0] / frames,
            d[2] / 1e3 / frames,
            d[3] / 1e3 / frames,
            d[4] / 1e3 / frames,
            d[1] / d[0].max(1.0),
            d[11] / d[0].max(1.0),
            d[12] / frames,
            d[6] / frames,
            d[7] / 1e3 / frames,
            d[10] / 1e6 / frames,
            d[8] / frames,
            d[9] / 1e3 / frames,
        );
        let k: Vec<[f64; 2]> = crate::safecopy::NOT_IN_PLACE
            .iter()
            .map(|r| [r[0].swap(0, Ordering::Relaxed) as f64 / frames, r[1].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames])
            .collect();
        tracing::debug!(
            "reads of title memory through the kernel per frame, by why not in place: into title memory {:.0} \
             ({:.1} MB), the runtime changing the mapping {:.0} ({:.1} MB), the guards' lock held {:.0} ({:.1} MB), view \
             memory not read-only by us now (open for writing, absent, an alias) {:.0} ({:.1} MB), memory the guards \
             do not keep (write-watched heaps, windows) {:.0} ({:.1} MB)",
            k[0][0], k[0][1], k[2][0], k[2][1], k[3][0], k[3][1], k[4][0], k[4][1], k[5][0], k[5][1],
        );
        let c: Vec<u64> = CARD_ORDER.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  done on the card in queue order instead of settling, per frame: title buffer copies whose bytes \
             flights write (on: {}) {:.1} ({:.3} MB; with {:.1} card copies of their bytes into other \
             copies over the destination that the submission refreshes after the copy), {:.1} left to the settle; \
             refreshes over bytes another copy's shaders write (on: {}) {:.1} followed by card \
             copies ({:.3} MB; {:.1} of them of copies not in the card's memory: windows), {:.1} left to the settle \
             (the first ones of each kind are said once, with why); {:.1} steps taken off the plan after the asking \
             (the title wrote their source under the flights' writes: copies, refreshes and fills), \
             and the waits that made {:.1} ms",
            u8::from(copy_late()),
            c[0] as f64 / frames,
            c[1] as f64 / 1e6 / frames,
            c[8] as f64 / frames,
            c[2] as f64 / frames,
            u8::from(refresh_late()),
            c[3] as f64 / frames,
            c[4] as f64 / 1e6 / frames,
            c[9] as f64 / frames,
            c[5] as f64 / frames,
            c[6] as f64 / frames,
            c[7] as f64 / 1e3 / frames,
        );
        let r: Vec<f64> = RECHECK.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "  steps taken off the plan after the asking, per frame, by why their source counted as written under \
             the flights' writes (not write-watched / the asking did not cover it / a 64 KiB page of it written \
             since the copy took it): title buffer copies {:.1} / {:.1} / {:.1}, refreshes (by piece) {:.1} / {:.1} / \
             {:.1}, fills {:.1} / {:.1} / {:.1}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
        );
        let f: Vec<u64> = READ_FIRST.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  the first blocked step of those settles, per frame: a fill of upload memory only one host copy's \
             shaders may write {:.1} (a copy on the card behind the flights could take it without the settle), \
             another fill {:.1}, a title buffer copy {:.1}, a read of ours {:.1}, a refresh of a copy over bytes \
             another copy's shaders write {:.1}, a step that may write title memory {:.1}; it read {:.3} MB on \
             average, and met {:.1} MB of declared shader writes",
            f[0] as f64 / frames,
            f[1] as f64 / frames,
            f[2] as f64 / frames,
            f[3] as f64 / frames,
            f[4] as f64 / frames,
            f[5] as f64 / frames,
            f[6] as f64 / 1e6 / n,
            f[7] as f64 / 1e6 / n,
        );
    }
    {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "the relay per frame: {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if inflight_fetch() {
            let i: Vec<f64> = INFLIGHT_STATS.iter().map(|i| i.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::debug!(
                "card copies' pieces fetched inside their flights per frame: {:.1} pieces \
                 ({:.2} MB) merged with no fetch of their own; {:.1} landings fetched after their flight (the wait above), {:.1} of \
                 them because a flight's pieces overflowed the slots",
                i[0],
                i[1] / (1 << 20) as f64,
                i[3],
                i[2],
            );
        }
    }
    {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::debug!(
            "title bytes put in under flights' shader writes per frame: {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    let mut add = |shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize| {
        let range = (address, address + len);
        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
            Some((_, ranges)) => {
                if !ranges.contains(&range) {
                    ranges.push(range);
                }
            }
            None => back.push((shadow.clone(), vec![range])),
        }
    };
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                add(shadow, *address, *len);
            }
        }
        // What the list's card copies write ([`copy_late`]).
        for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            add(shadow, *address, *len);
        }
    }
    back
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    // Diagnostics: the constants the list read in the heap view, against
    // what they held at its submission.
    #[cfg(feature = "diagnostics")]
    list.deferred().heap_constants.compare();
    let texture_backs = std::mem::take(&mut list.deferred().texture_backs);
    if !texture_backs.is_empty() {
        crate::copyback::ran(texture_backs);
    }
    let readback_backs = std::mem::take(&mut list.deferred().readback_backs);
    if !readback_backs.is_empty() {
        crate::copyback::readbacks::land(readback_backs);
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    let _zone = larp_tracy::zone!("hand back what shaders wrote");
    // Every range first (the pieces that differ, found on several threads),
    // then the merges, in order. Each byte compared once: the world
    // declares dozens of views of its 174 MB heap that overlap almost
    // entirely, and comparing every one whole was gigabytes a frame
    // (0.3-0.5 s) for the few MB shaders wrote. Only ranges that overlap or
    // touch are joined: what lies between two was not given to shaders
    // (the snapshot does not hold it).
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            continue;
        }
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let written = shadow.copy_back_with(*from, to - from, found);
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
    }
    for (shadow, declared) in back {
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(supported = mesh, "host device: mesh shaders");
            mesh
        })
    }

    /// The host device as `ID3D12Device10` if it reports relaxed format
    /// casting (`D3D12_OPTIONS12.RelaxedFormatCastingSupported`): what makes
    /// a texture castable to formats outside its family
    /// (`crate::formatviews`); with the answer and whether the device has
    /// that interface. Asked once.
    pub(crate) fn format_casting(&self) -> (Option<&'static ID3D12Device10>, bool, bool) {
        static CASTING: OnceLock<(Option<ID3D12Device10>, bool, bool)> = OnceLock::new();
        let (device, relaxed, device10) = CASTING.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS12,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let relaxed = ok && options.RelaxedFormatCastingSupported.as_bool();
            let device = self.device.cast::<ID3D12Device10>().ok();
            let device10 = device.is_some();
            (device.filter(|_| relaxed), relaxed, device10)
        });
        (device.as_ref(), *relaxed, *device10)
    }

    /// The host device as `ID3D12Device10`, whose creation calls take a
    /// texture's first layout (`crate::resource` `host_texture`).
    pub(crate) fn device10(&self) -> Option<&'static ID3D12Device10> {
        static DEVICE: OnceLock<Option<ID3D12Device10>> = OnceLock::new();
        DEVICE.get_or_init(|| self.device.cast().ok()).as_ref()
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host device: depth bounds test");
            supported
        })
    }

    /// A new list, open for recording on one of this thread's allocators.
    #[track_caller]
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.counted_list(true)
    }

    /// A new list, closed and on no allocator, as one given back is
    /// ([`HostList::release`]): [`HostList::reset`] opens it.
    #[track_caller]
    pub(crate) fn new_closed_list(&self) -> windows::core::Result<HostList> {
        self.counted_list(false)
    }

    #[track_caller]
    fn counted_list(&self, open: bool) -> windows::core::Result<HostList> {
        crate::made::at("host list", 0);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list(open);
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list of their own, for the card copies'
    /// lists ([`CardWork`], [`RelayFetch`]): sent and waited for on threads
    /// of their own, they keep their allocators.
    #[track_caller]
    fn own_pair(&self) -> Option<Prelude> {
        crate::made::at("allocator and list", 0);
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        match made {
            Ok(pair) => Some(pair),
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: no allocator and list");
                None
            }
        }
    }

    /// A closed list of `kind` (`crate::allocators`) on no allocator, for a
    /// list of ours opened on the allocators of the thread that records it
    /// (preludes, lists behind, the sends ahead of a submission).
    #[track_caller]
    fn closed_list(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        crate::made::at(if kind == crate::allocators::COPY { "copy list" } else { "list" }, 0);
        match crate::allocators::closed_list(kind, &self.device) {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "host lists: no list of our own");
                None
            }
        }
    }

    /// [`Host::closed_list`] for a host list's prelude or list behind,
    /// counted as a prelude ([`LISTS`]).
    #[track_caller]
    fn prelude_list(&self) -> Option<ID3D12GraphicsCommandList> {
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        self.closed_list(crate::allocators::DIRECT)
    }

    /// A host list, open on one of this thread's allocators or closed on
    /// none.
    fn make_list(&self, open: bool) -> windows::core::Result<HostList> {
        let _zone = larp_tracy::zone!("host list made");
        let (lease, list) = if open {
            let (lease, list) = crate::allocators::create(crate::allocators::DIRECT, &self.device)?;
            (Some(lease), list)
        } else {
            (None, crate::allocators::closed_list(crate::allocators::DIRECT, &self.device)?)
        };
        {
            let prelude = OnceLock::new();
            #[cfg(feature = "diagnostics")]
            crate::passes::watch(&list);
            let list7 = list.cast::<ID3D12GraphicsCommandList7>()?;
            Ok(HostList {
                list,
                list7,
                deferred: Mutex::default(),
                held_lately: Default::default(),
                scratch: Mutex::default(),
                named: Mutex::default(),
                entries: Mutex::default(),
                away: Mutex::default(),
                has_away: std::sync::atomic::AtomicBool::new(false),
                dirty: std::sync::atomic::AtomicBool::new(lease.is_some()),
                has_open_uses: std::sync::atomic::AtomicBool::new(false),
                twins: Mutex::default(),
                pass_state: std::sync::atomic::AtomicBool::new(false),
                uses_changed: std::sync::atomic::AtomicU64::new(0),
                texture_writes: std::sync::atomic::AtomicU64::new(0),
                prelude,
                behind: OnceLock::new(),
                leases: Mutex::new([lease, None, None]),
                pipelines: Mutex::default(),
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                card_constants: Mutex::default(),
                card_reads: Mutex::default(),
                rt_read: std::sync::atomic::AtomicBool::new(false),
                rt_write: std::sync::atomic::AtomicBool::new(false),
                repeat: std::sync::atomic::AtomicU8::new(0),
                hudless: std::sync::atomic::AtomicU64::new(0),
                card_fills: Mutex::default(),
                card_declared: Mutex::default(),
                card_closed: Mutex::default(),
                id: std::sync::atomic::AtomicU64::new(fresh_id()),
                refresh_epoch: std::sync::atomic::AtomicU64::new(0),
                _alive: Counted::new(),
                queries: crate::query::OnList::default(),
                zones: crate::cardzones::OnList::default(),
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                barrier_marks: Mutex::default(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: plain fences on our device.
                let fence = || unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok();
                let now = std::time::Instant::now();
                Some(CardClock {
                    fences: [fence()?, fence()?],
                    host: self.fences.clone(),
                    state: Mutex::new(ClockState {
                        sent: [0; 2],
                        idle: [Some(now); 2],
                        none: None,
                        waits: Default::default(),
                        held: [None; 2],
                        both: None,
                    }),
                    sent: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                    waits: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            for queue in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
                let name = format!("larp-card-clock-{}", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_watch(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its idle times stay 0");
                }
                let name = format!("larp-card-clock-{}-held", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_held(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its held times stay 0");
                }
            }
        });
        Some(clock)
    }

    /// A list for the sends ahead of a submission ([`Host::small_send`]
    /// and the others), open on one of this thread's allocators: one whose
    /// submission has finished, or a new one. [`keep_small`] keeps it once
    /// it is closed and sent.
    fn small_list(&self) -> Option<Small> {
        let finished = FINISHED.load(Ordering::Acquire);
        let mut dropped_leases = Vec::new();
        let mut dropped_held = Vec::new();
        let kept = {
            let mut pool = SMALL_LISTS.lock().unwrap_or_else(|e| e.into_inner());
            // Those whose submission has finished give their allocators back
            // (and drop their held shadow Arcs) outside the `SMALL_LISTS` lock.
            for (_, lease, _, held) in pool.iter_mut().filter(|(n, ..)| *n <= finished) {
                if let Some(l) = lease.take() {
                    dropped_leases.push(l);
                }
                if !held.is_empty() {
                    dropped_held.push(std::mem::take(held));
                }
            }
            pool.iter().position(|(n, ..)| *n <= finished).map(|i| pool.swap_remove(i).2)
        };
        drop(dropped_leases);
        drop(dropped_held);
        let list = match kept {
            Some(list) => list,
            None => self.closed_list(crate::allocators::DIRECT)?,
        };
        match crate::submitzones::host(|| crate::allocators::open(crate::allocators::DIRECT, &list)) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "submissions: a list sent ahead of one did not open");
                None
            }
        }
    }

    /// A list of ours with the title's wait for earlier work as
    /// `crate::barriers::sync_wait` records it, for a title list submitted
    /// again with no reset since ([`Repeat`]): one of the small lists, kept
    /// until submission `number` has finished, so that no list is sent
    /// again while it may be on the card. `None` where no list could be
    /// had, the wait not be recorded or the list not be closed.
    fn sync_list(&self, number: u64) -> Option<ID3D12CommandList> {
        let (lease, list) = self.small_list()?;
        crate::cardzones::layer(&list, false, "layer: title's waits for earlier work, recorded again");
        let recorded = crate::barriers::sync_on(&list).is_ok();
        // (A list not sent is not closed for the card's times: they are
        // not read.)
        if recorded {
            crate::cardzones::layer_close(&list);
        }
        // SAFETY: an open list of ours; closed also where nothing was
        // recorded, as a list kept is.
        let closed = unsafe { list.Close() }.is_ok();
        let out = if recorded && closed { list.cast().ok() } else { None };
        keep_small(number, (lease, list), Vec::new());
        out
    }

    /// Ahead of submission `number`'s lists, and of the card's other copies
    /// ([`Host::card_before`]): the bytes of taken buffers of the
    /// write-combined heap and of buffer objects waiting to go up to their
    /// copies (`crate::shadow::owned_sends`, `crate::wcheap`,
    /// `crate::bufobj`).
    ///
    /// Buffer objects' and taken buffers' go to the copy queue
    /// ([`Host::copy_send`]), in the order they were taken, and order
    /// neither host queue: every host submission from this one on goes
    /// behind them ([`Host::behind_copies`]). Each was taken at the title's
    /// event for its bytes (a write lock's close, initial data, a use under
    /// an open lock), into a buffer of its own in the card's memory. On the
    /// console a CPU write there is seen by all GPU work that has not run, so
    /// the title itself keeps lists still to run from depending on those
    /// bytes as they were: a buffer object no shader writes (it leaves the
    /// class otherwise), and a taken ring member is written by the CPU again
    /// only once the lists of its last use are behind the title's latency
    /// limit, their async work joined to the graphics queue.
    /// Nothing the layer's own work in a list does reads or writes
    /// these copies (their shader writes are not declared, compared or
    /// copied back).
    ///
    /// A readback object's (`crate::copyback`) stays on the graphics queue
    /// behind every compute flight the card may still run: the layer copies
    /// it back behind its writers, and no rule of the title's read so far
    /// orders a CPU write into it against that.
    /// Unified path (`LARP_OPT_COPY_BATCH`): drains disjoint `pieces_send`,
    /// `small_send` (non-readback), and `heapfeed` copies into a single
    /// `copy_send_refs` submission with zero per-copy COM clones and batched retirement.
    fn small_and_heap_send(&self, number: u64, batch: Option<&mut PreSubmitBatch>) {
        let _zone = larp_tracy::zone!("small_and_heap_send");
        let pieces = crate::pieces::take();
        let owned_all = if crate::shadow::owned_sends_waiting() {
            crate::shadow::owned_sends(number)
        } else {
            Vec::new()
        };
        let (owned, up): (Vec<_>, Vec<_>) = owned_all
            .into_iter()
            .partition(|send| send.copy.readback().is_some());
        let heap = if crate::heapfeed::queued() {
            crate::heapfeed::take_for_send(number)
        } else {
            None
        };
        let total = pieces.len() + up.len() + heap.as_ref().map_or(0, |(q, _)| q.len());
        if total > 0 {
            if crate::perf_flags::opt_async_copy()
                && let Some(tx) = copy_worker_tx()
            {
                let tiles_wait = if !pieces.is_empty() {
                    crate::sparse::send(self);
                    self.tiles_sent.load(Ordering::Relaxed)
                } else {
                    0
                };
                // Any earlier sync copies on `copy_queue` will also be covered
                // by `larp-copy`'s FIFO `Signal(copy_val)`.
                COPIES_UNSIGNALLED.store(false, Ordering::Release);
                let copy_val = self.copy_sent.fetch_add(1, Ordering::AcqRel) + 1;
                COPY_WORKER_PENDING.fetch_add(1, Ordering::Release);
                if tx
                    .send(CopyJob::Batch(CopyBatch {
                        number,
                        copy_val,
                        tiles_wait,
                        pieces,
                        up,
                        heap,
                    }))
                    .is_err()
                {
                    fail(format_args!(
                        "larp-copy worker exited unexpectedly after reserving copy fence {copy_val}"
                    ));
                }
            } else {
                drain_copy_worker();
                if !pieces.is_empty() {
                    crate::sparse::send(self);
                    self.copies_behind_tiles();
                }
                let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(total);
                for c in &pieces {
                    copies.push(CopyRef {
                        class: c.class,
                        to: &c.to,
                        from: &c.from,
                        offset: c.offset,
                        at: c.at,
                        len: c.len,
                    });
                }
                for send in &up {
                    copies.push(CopyRef {
                        class: if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken },
                        to: &send.copy.buffer,
                        from: &send.upload,
                        offset: send.offset,
                        at: send.dst_offset,
                        len: send.len,
                    });
                }
                if let Some((ref queued, ref buffer)) = heap {
                    for q in queued {
                        copies.push(CopyRef {
                            class: CopyClass::Heap,
                            to: buffer,
                            from: &q.buffer,
                            offset: q.offset,
                            at: q.at,
                            len: q.len,
                        });
                    }
                }
                self.copy_send_refs_inner(number, &copies, true);
                drop(copies);
                if !pieces.is_empty() {
                    crate::pieces::sent(&pieces);
                }
                let mut retired_bytes: usize = pieces
                    .iter()
                    .fold(0usize, |acc, c| acc.saturating_add(c.len as usize));
                let mut retired_up: Vec<ID3D12Resource> = Vec::new();
                let mut retired_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>> =
                    Vec::with_capacity(up.len());
                for send in up {
                    if send.own_buffer() {
                        retired_bytes = retired_bytes.saturating_add(send.own_bytes() as usize);
                        retired_up.push(send.upload);
                    }
                    retired_shadows.push(send.copy);
                }
                if let Some((queued, _buffer)) = heap {
                    for q in queued {
                        if q.arena.is_none() {
                            retired_bytes = retired_bytes.saturating_add(q.len as usize);
                            retired_up.push(q.buffer);
                        }
                    }
                }
                if !pieces.is_empty() || !retired_up.is_empty() || !retired_shadows.is_empty() {
                    retire_release_at(number, retired_bytes, (pieces, retired_up, retired_shadows));
                }
            }
        }
        if owned.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_READBACK, |t| {
            owned
                .iter()
                .any(|send| t.names(std::sync::Arc::as_ptr(&send.copy) as usize))
        });
        if let Some(batch) = batch {
            batch.mark_readback_upload();
            let list = batch.open(self, "no host list to send readback objects' bytes up");
            // SAFETY: `list` is open on this thread's allocator; buffers are
            // held in `batch` until `flush` executes and retires them for `number`.
            unsafe {
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }]);
                for send in &owned {
                    list.CopyBufferRegion(&send.copy.buffer, send.dst_offset, &send.upload, send.offset, send.len);
                }
            }
            let mut retired_up: Vec<ID3D12Resource> = Vec::new();
            let mut retired_bytes: usize = 0;
            for send in owned {
                if send.own_buffer() {
                    retired_bytes = retired_bytes.saturating_add(send.own_bytes() as usize);
                    retired_up.push(send.upload);
                }
                batch.push_held(send.copy);
            }
            if !retired_up.is_empty() {
                batch.push_post(PreSubmitPost::ReadbackRelease {
                    bytes: retired_bytes,
                    buffers: retired_up,
                });
            }
            return;
        }
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list to send readback objects' bytes up"));
        };
        crate::cardzones::layer(&list, true, "layer: readback objects' bytes up");
        // SAFETY: the list's last submission finished; live buffers (held
        // with the list until this one has).
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }]);
                for send in &owned {
                    list.CopyBufferRegion(&send.copy.buffer, send.dst_offset, &send.upload, send.offset, send.len);
                }
                crate::cardzones::layer_close(&list);
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("readback objects' bytes could not be sent up ({e})"));
        }
        self.card_sent(crate::queues::GRAPHICS);
        let mut held: Vec<std::sync::Arc<crate::shadow::Shadow>> = Vec::with_capacity(owned.len());
        let mut retired_up: Vec<ID3D12Resource> = Vec::new();
        let mut retired_bytes: usize = 0;
        for send in owned {
            if send.own_buffer() {
                retired_bytes = retired_bytes.saturating_add(send.own_bytes() as usize);
                retired_up.push(send.upload);
            }
            held.push(send.copy);
        }
        if !retired_up.is_empty() {
            retire_release(retired_bytes, retired_up);
        }
        keep_small(number, (lease, list), held);
    }

    fn small_send(&self, number: u64, batch: Option<&mut PreSubmitBatch>) {
        let _zone = larp_tracy::zone!("small_send");
        let owned = if crate::shadow::owned_sends_waiting() { crate::shadow::owned_sends(number) } else { Vec::new() };
        if owned.is_empty() {
            return;
        }
        let (owned, up): (Vec<_>, Vec<_>) = owned.into_iter().partition(|send| send.copy.readback().is_some());
        if !up.is_empty() {
            let copies: Vec<CopyUp> = up
                .iter()
                .map(|send| CopyUp {
                    class: if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken },
                    to: send.copy.buffer.clone(),
                    from: send.upload.clone(),
                    offset: send.offset,
                    at: send.dst_offset,
                    len: send.len,
                })
                .collect();
            self.copy_send(number, &copies);
            // Until this submission has finished (it is counted started),
            // whose queue runs behind the copies: the copies they go into,
            // and the upload buffers of their own (an arena's piece is kept
            // by its arena until then).
            for send in up {
                if send.own_buffer() {
                    retire(send.upload);
                }
                retire(send.copy);
            }
        }
        if owned.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_READBACK, |t| owned.iter().any(|send| t.names(std::sync::Arc::as_ptr(&send.copy) as usize)));
        if let Some(batch) = batch {
            batch.mark_readback_upload();
            let list = batch.open(self, "no host list to send readback objects' bytes up");
            // SAFETY: `list` is open on this thread's allocator; buffers are
            // held in `batch` until `flush` executes and retires them for `number`.
            unsafe {
                // What shaders of submissions before wrote, first.
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
                // In the order they were made: a later one holds later bytes.
                for send in &owned {
                    list.CopyBufferRegion(&send.copy.buffer, send.dst_offset, &send.upload, send.offset, send.len);
                }
            }
            let mut retired_up: Vec<ID3D12Resource> = Vec::new();
            for send in owned {
                if send.own_buffer() {
                    retired_up.push(send.upload);
                }
                batch.push_held(send.copy);
            }
            if !retired_up.is_empty() {
                batch.push_post(PreSubmitPost::ReadbackRetire(retired_up));
            }
            return;
        }
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list to send readback objects' bytes up"));
        };
        crate::cardzones::layer(&list, true, "layer: readback objects' bytes up");
        // SAFETY: the list's last submission finished; live buffers (held
        // with the list until this one has).
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                // What shaders of submissions before wrote, first.
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
                // In the order they were made: a later one holds later bytes.
                for send in &owned {
                    list.CopyBufferRegion(&send.copy.buffer, send.dst_offset, &send.upload, send.offset, send.len);
                }
                crate::cardzones::layer_close(&list);
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("readback objects' bytes could not be sent up ({e})"));
        }
        self.card_sent(crate::queues::GRAPHICS);
        let mut held: Vec<std::sync::Arc<crate::shadow::Shadow>> = Vec::new();
        for send in owned {
            // Until this submission has finished (it is counted started);
            // an arena's piece is kept by its arena until then.
            if send.own_buffer() {
                retire(send.upload);
            }
            held.push(send.copy);
        }
        keep_small(number, (lease, list), held);
    }

    /// A list of the copy queue's for [`Host::copy_send`], open on one of
    /// this thread's copy allocators: one whose submission has finished, or
    /// a new one. [`keep_copy`] keeps it once it is closed and sent.
    fn copy_list(&self) -> Option<Small> {
        let finished = FINISHED.load(Ordering::Acquire);
        let mut dropped_leases = Vec::new();
        let kept = {
            let mut pool = COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner());
            // Those whose submission has finished give their allocators back
            // (dropped outside COPY_LISTS so allocator.Reset() does not hold the lock).
            for (_, lease, _) in pool.iter_mut().filter(|(n, ..)| *n <= finished) {
                if let Some(l) = lease.take() {
                    dropped_leases.push(l);
                }
            }
            pool.iter().position(|(n, ..)| *n <= finished).map(|i| pool.swap_remove(i).2)
        };
        drop(dropped_leases);
        let list = match kept {
            Some(list) => list,
            None => self.closed_list(crate::allocators::COPY)?,
        };
        match crate::submitzones::host(|| crate::allocators::open(crate::allocators::COPY, &list)) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "copy queue: no list");
                None
            }
        }
    }

    /// Ahead of submission `number`'s lists, under the submission lock:
    /// `copies` go to the copy queue in the order given, which is the order
    /// their bytes were taken ([`copy_runs`]: a copy all of whose bytes
    /// later ones write is left out; each run is a list of its own and an
    /// `ExecuteCommandLists` call of its own, in order, its copies writing no
    /// byte another copy of the run writes; a byte two runs write is written
    /// by the later run last, the calls finishing in order on the queue).
    /// The copy queue's fence is signalled behind them where the next host
    /// submission's queue goes behind them ([`Host::behind_copies`]), so
    /// that one submission's sends of every class take one signal. The lists
    /// are used again once submission `number` has finished; what they read
    /// and write (the upload buffers and the destinations) is the caller's
    /// to keep until then.
    pub(crate) fn copy_send(&self, number: u64, copies: &[CopyUp]) {
        if copies.is_empty() {
            return;
        }
        let refs: Vec<CopyRef<'_>> = copies
            .iter()
            .map(|c| CopyRef {
                class: c.class,
                to: &c.to,
                from: &c.from,
                offset: c.offset,
                at: c.at,
                len: c.len,
            })
            .collect();
        self.copy_send_refs(number, &refs);
    }

    /// Processes one FIFO copy batch on `larp-copy`: orders the copy queue
    /// behind any required tile mappings, records and executes the copy lists
    /// using this thread's COPY allocators, signals `copy_fence` to the
    /// reserved `copy_val`, and retires the batch's resources.
    fn run_copy_batch(&self, batch: CopyBatch) {
        let _zone = larp_tracy::zone!("larp-copy: batch");
        let CopyBatch { number, copy_val, tiles_wait, pieces, up, heap } = batch;
        if tiles_wait > 0 {
            let prev = self.tiles_waited.load(Ordering::Relaxed);
            if tiles_wait > prev {
                self.tiles_waited.store(tiles_wait, Ordering::Relaxed);
                // SAFETY: a plain query of our fence.
                if unsafe { self.tiles_fence.GetCompletedValue() } < tiles_wait {
                    // SAFETY: our copy queue and tiles fence, whose signal is
                    // already on the graphics queue.
                    if let Err(e) = unsafe { self.copy_queue.Wait(&self.tiles_fence, tiles_wait) } {
                        fail(format_args!(
                            "the copy queue could not be told to wait for the tile mappings ({e})"
                        ));
                    }
                    crate::pieces::copies_waited();
                }
            }
        }
        let total = pieces.len() + up.len() + heap.as_ref().map_or(0, |(q, _)| q.len());
        let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(total);
        for c in &pieces {
            copies.push(CopyRef {
                class: c.class,
                to: &c.to,
                from: &c.from,
                offset: c.offset,
                at: c.at,
                len: c.len,
            });
        }
        for send in &up {
            copies.push(CopyRef {
                class: if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken },
                to: &send.copy.buffer,
                from: &send.upload,
                offset: send.offset,
                at: send.dst_offset,
                len: send.len,
            });
        }
        if let Some((ref queued, ref buffer)) = heap {
            for q in queued {
                copies.push(CopyRef {
                    class: CopyClass::Heap,
                    to: buffer,
                    from: &q.buffer,
                    offset: q.offset,
                    at: q.at,
                    len: q.len,
                });
            }
        }
        self.copy_send_refs_inner(number, &copies, false);
        drop(copies);
        // SAFETY: our copy queue and copy fence; `copy_val` was reserved in
        // strict FIFO order by the submit thread.
        if let Err(e) = unsafe { self.copy_queue.Signal(&self.copy_fence, copy_val) } {
            fail(format_args!("the copy queue's fence could not be signalled ({e})"));
        }
        COPY_COUNTS[COPY_SIGNAL_COUNT].fetch_add(1, Ordering::Relaxed);
        if !pieces.is_empty() {
            crate::pieces::sent(&pieces);
        }
        let mut retired_bytes: usize = pieces
            .iter()
            .fold(0usize, |acc, c| acc.saturating_add(c.len as usize));
        let mut retired_up: Vec<ID3D12Resource> = Vec::new();
        let mut retired_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>> =
            Vec::with_capacity(up.len());
        for send in up {
            if send.own_buffer() {
                retired_bytes = retired_bytes.saturating_add(send.own_bytes() as usize);
                retired_up.push(send.upload);
            }
            retired_shadows.push(send.copy);
        }
        if let Some((queued, _buffer)) = heap {
            for q in queued {
                if q.arena.is_none() {
                    retired_bytes = retired_bytes.saturating_add(q.len as usize);
                    retired_up.push(q.buffer);
                }
            }
        }
        if !pieces.is_empty() || !retired_up.is_empty() || !retired_shadows.is_empty() {
            retire_release_at(number, retired_bytes, (pieces, retired_up, retired_shadows));
        }
    }

    pub(crate) fn copy_send_refs(&self, number: u64, copies: &[CopyRef<'_>]) {
        drain_copy_worker();
        self.copy_send_refs_inner(number, copies, true);
    }

    fn copy_send_refs_inner(&self, number: u64, copies: &[CopyRef<'_>], mark_unsignalled: bool) {
        let _zone = larp_tracy::zone!("copy_send");
        if copies.is_empty() {
            return;
        }
        let opt = crate::perf_flags::opt_copy_batch();
        let mut runs = {
            let _sub = larp_tracy::zone_fine!("copy_send: runs");
            copy_runs(copies)
        };
        if runs.is_empty() {
            return;
        }
        let emit_run = |list: &ID3D12GraphicsCommandList,
                        run: &mut [usize],
                        local: &mut [u64; 2 * COPY_CLASSES]| unsafe {
            if opt {
                if run.len() > 2 {
                    run.sort_unstable_by_key(|&i| {
                        let c = &copies[i];
                        (c.to.as_raw() as usize, c.from.as_raw() as usize, c.at)
                    });
                }
                let mut i = 0;
                while i < run.len() {
                    let first = &copies[run[i]];
                    let mut len = first.len;
                    let to_raw = first.to.as_raw();
                    let from_raw = first.from.as_raw();
                    while i + 1 < run.len() {
                        let next = &copies[run[i + 1]];
                        if next.class as usize == first.class as usize
                            && next.to.as_raw() == to_raw
                            && next.from.as_raw() == from_raw
                            && first.at + len == next.at
                            && first.offset + len == next.offset
                        {
                            len += next.len;
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    list.CopyBufferRegion(first.to, first.at, first.from, first.offset, len);
                    local[2 * first.class as usize] += 1;
                    local[2 * first.class as usize + 1] += len;
                    i += 1;
                }
            } else {
                for &idx in run.iter() {
                    let copy = &copies[idx];
                    list.CopyBufferRegion(copy.to, copy.at, copy.from, copy.offset, copy.len);
                    local[2 * copy.class as usize] += 1;
                    local[2 * copy.class as usize + 1] += copy.len;
                }
            }
        };
        let mut first_list: Option<Small> = None;
        if opt && runs.len() > 1 {
            let Some((lease, list)) = ({
                let _sub = larp_tracy::zone_fine!("copy_send: copy_list");
                self.copy_list()
            }) else {
                fail(format_args!("no list for the copy queue"));
            };
            if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
                let global = D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COPY,
                    SyncAfter: D3D12_BARRIER_SYNC_COPY,
                    AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                    AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
                };
                let group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
                };
                let mut local = [0u64; 2 * COPY_CLASSES];
                // SAFETY: `list` is open on this thread's copy allocator; buffers
                // stay live until `number` finishes; global COPY_DEST->COPY_DEST
                // enhanced barrier orders overlapping runs on a COPY queue.
                let sent = unsafe {
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        {
                            let _sub = larp_tracy::zone_fine!("copy_send: record");
                            for (r_idx, run) in runs.iter_mut().enumerate() {
                                if r_idx > 0 {
                                    list7.Barrier(&[group]);
                                }
                                emit_run(&list, run, &mut local);
                            }
                        }
                        {
                            let _sub = larp_tracy::zone_fine!("copy_send: close_and_exec");
                            list.Close()?;
                            self.copy_queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                        }
                        Ok(())
                    })
                };
                if let Err(e) = sent {
                    fail(format_args!("copies could not be sent on the copy queue ({e})"));
                }
                keep_copy(number, (lease, list));
                for (idx, val) in local.into_iter().enumerate() {
                    if val != 0 {
                        COPY_COUNTS[idx].fetch_add(val, Ordering::Relaxed);
                    }
                }
                COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Ordering::Relaxed);
                if mark_unsignalled {
                    COPIES_UNSIGNALLED.store(true, Ordering::Release);
                }
                return;
            }
            // Reuse the already-open base list for the first fallback run.
            first_list = Some((lease, list));
        }
        for run in &mut runs {
            let Some((lease, list)) = first_list.take().or_else(|| {
                let _sub = larp_tracy::zone_fine!("copy_send: copy_list");
                self.copy_list()
            }) else {
                fail(format_args!("no list for the copy queue"));
            };
            let mut local = [0u64; 2 * COPY_CLASSES];
            // SAFETY: the list's last submission finished; live buffers (the
            // caller keeps them until this one has).
            let sent = unsafe {
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    {
                        let _sub = larp_tracy::zone_fine!("copy_send: record");
                        emit_run(&list, run, &mut local);
                    }
                    {
                        let _sub = larp_tracy::zone_fine!("copy_send: close_and_exec");
                        list.Close()?;
                        self.copy_queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    }
                    Ok(())
                })
            };
            if let Err(e) = sent {
                fail(format_args!("copies could not be sent on the copy queue ({e})"));
            }
            keep_copy(number, (lease, list));
            for (idx, val) in local.into_iter().enumerate() {
                if val != 0 {
                    COPY_COUNTS[idx].fetch_add(val, Ordering::Relaxed);
                }
            }
            COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Ordering::Relaxed);
            if mark_unsignalled {
                COPIES_UNSIGNALLED.store(true, Ordering::Release);
            }
        }
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// copy queue has run everything sent to it so far ([`Host::copy_send`]):
    /// the copy queue's fence signalled behind what it was sent since its
    /// last signal, and a wait on the queue for that value, unless the
    /// queue was told to wait for that much before or the fence has reached
    /// it. Counted ([`COPY_WAITS`]) where the queue was not behind it yet.
    /// Called under the submission lock, as [`Host::copy_send`] is; taken
    /// under the lock of [`Host::copy_waited`], so that whatever any thread
    /// sends to the queue after it returns is behind the copies.
    fn behind_copies(&self, queue: usize) {
        if COPIES_UNSIGNALLED.load(Ordering::Acquire) && COPIES_UNSIGNALLED.swap(false, Ordering::AcqRel) {
            drain_copy_worker();
            let value = self.copy_sent.fetch_add(1, Ordering::AcqRel) + 1;
            // SAFETY: our queue and its fence; `larp-copy` is drained.
            if let Err(e) = unsafe { self.copy_queue.Signal(&self.copy_fence, value) } {
                fail(format_args!("the copy queue's fence could not be signalled ({e})"));
            }
            COPY_COUNTS[COPY_SIGNAL_COUNT].fetch_add(1, Ordering::Relaxed);
        }
        let value = self.copy_sent.load(Ordering::Acquire);
        let mut waited = self.copy_waited.lock().unwrap_or_else(|e| e.into_inner());
        if value <= waited[queue] {
            return;
        }
        waited[queue] = value;
        COPY_WAITS[0].fetch_add(1, Ordering::Relaxed);
        // SAFETY: a plain query.
        if unsafe { self.copy_fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and the copy queue's fence (wait-before-signal is
        // legal on D3D12 monitored fences while `larp-copy` is signalling).
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.copy_fence, value) } {
            fail(format_args!("a host queue could not be told to wait for the copy queue ({e})"));
        }
        COPY_WAITS[1].fetch_add(1, Ordering::Relaxed);
        crate::cardzones::behind(queue, crate::cardzones::WAIT_COPY);
    }

    /// Ahead of submission `number`'s lists and of everything else of it:
    /// the pieces' bytes waiting to go up (`crate::pieces`), on the copy
    /// queue, as the title's pager puts its page mappings on a copy queue of
    /// its own that nothing orders against its other queues. Every host
    /// submission from this one on goes behind them
    /// ([`Host::behind_copies`]).
    ///
    /// A piece's memory is a chunk of a reserved buffer, mapped on the
    /// graphics queue (`crate::sparse`): the mappings of every chunk taken
    /// so far go out first here, which holds those of every copy taken (a
    /// piece takes its chunks before its bytes are queued), and the copy
    /// queue goes behind them ([`Host::copies_behind_tiles`]).
    fn pieces_send(&self, number: u64) {
        let _zone = larp_tracy::zone!("pieces_send");
        let copies = crate::pieces::take();
        if copies.is_empty() {
            return;
        }
        crate::sparse::send(self);
        self.copies_behind_tiles();
        self.copy_send(number, &copies);
        crate::pieces::sent(&copies);
        // Until this submission has finished (it is counted started), whose
        // queue runs behind the copies: the upload memory, and the buffer
        // written (a piece's own buffer is let go when its piece's release
        // has settled, which can be before the copy has run).
        if crate::perf_flags::opt_copy_batch() {
            retire(copies);
        } else {
            for c in copies {
                retire(c.from);
                retire(c.to);
            }
        }
    }

    /// Ahead of submission `number`'s lists: what waits in
    /// `crate::texevents`. The slots showing textures whose memory was
    /// released keep them for the lists that may still read them
    /// (`crate::texevents::linger`), and are made null last here, once
    /// those have finished; one list moves the textures filled again to
    /// the copy state, copies every upload, and moves every texture of the
    /// drain to the shader-read state, where they stay; then the slots the
    /// events wrote are made, but those held on what they showed
    /// (`crate::texevents::hold`); then the held slots whose texture's
    /// copy now runs before every list that may read them, or whose texture
    /// left the registry.
    fn texture_send(&self, number: u64, mut batch: Option<&mut PreSubmitBatch>) {
        let _zone = larp_tracy::zone!("texture_send");
        // The mip handles' first: a handle's slots are made again after its
        // texture's copies, under the same holds.
        self.mips_send(number, batch.as_deref_mut());
        if let Some(drained) = crate::texevents::take() {
            self.texture_drain(number, drained, batch.as_deref_mut());
        }
        if let Some(batch) = batch {
            // Defer `due` flips and `lingered` unbinds only when the batch has
            // pending mip/drain descriptor publications that must run first.
            // Otherwise run immediately so descriptor flips complete before
            // title lists are submitted and non-descriptor batches can fold.
            if batch.has_descriptor_post() {
                batch.push_post(PreSubmitPost::TextureFinish);
            } else {
                Self::texture_send_finish();
            }
        } else {
            Self::texture_send_finish();
        }
    }

    fn texture_send_finish() {
        let due = crate::texevents::due();
        if !due.is_empty() {
            let _zone = larp_tracy::zone!("texture_send: due flips");
            let began = std::time::Instant::now();
            for handle in due {
                crate::descriptor::mirror_now(handle);
                crate::texevents::tried(handle);
            }
            crate::texevents::flips_took(began.elapsed().as_micros() as u64);
        }
        // Last, so that a slot held on a released texture is flipped
        // first: the slots whose released texture no list reads any more.
        {
            let _zone = larp_tracy::zone!("texture_send: lingered");
            for (handle, hosted) in crate::texevents::lingered(finished()) {
                // (A slot shows only a texture that was made.)
                if let Some(texture) = hosted.made()
                    && crate::descriptor::unmake_shown(handle, texture)
                {
                    crate::slotfree::nulled(
                        handle,
                        false,
                        || "a released texture of the registry".to_string(),
                        || "by the end of a linger".to_string(),
                    );
                    crate::texevents::nulled();
                }
            }
        }
    }

    /// [`Host::texture_send`]'s drain of what the events queued.
    fn texture_drain(&self, number: u64, drained: crate::texevents::Drained, batch: Option<&mut PreSubmitBatch>) {
        let _zone = larp_tracy::zone!("texture_drain");
        // Slots showing a texture whose memory was released keep it for
        // the lists that may still read them (`crate::texevents::linger`).
        for (handle, hosted) in drained.unbind {
            crate::texevents::linger(handle, hosted, number);
        }
        if let Some(batch) = batch {
            let mut sent_hosted: Vec<std::sync::Arc<crate::texevents::Hosted>> = Vec::new();
            if !drained.uploads.is_empty() {
                // (Its textures are the title's streamed ones, named by views
                // in heaps: not tracked per flight.)
                self.graphics_send(crate::queues::SEND_EVENT_TEXTURES, |_| false);
                let read = crate::texevents::shader_read();
                let mut seen = std::collections::BTreeSet::new();
                let textures: Vec<(&std::sync::Arc<crate::texevents::Hosted>, &ID3D12Resource)> = drained
                    .uploads
                    .iter()
                    .map(|u| &u.hosted)
                    .filter(|h| seen.insert(std::sync::Arc::as_ptr(*h) as usize))
                    .filter_map(|h| Some((h, h.texture(crate::texevents::Maker::Drain)?)))
                    .collect();
                let to_copy: Vec<D3D12_RESOURCE_BARRIER> = textures
                    .iter()
                    .filter(|(h, _)| h.ready() || batch.is_mips_drained(h))
                    .map(|(_, texture)| transition(texture, read, D3D12_RESOURCE_STATE_COPY_DEST))
                    .collect();
                let to_read: Vec<D3D12_RESOURCE_BARRIER> =
                    textures.iter().map(|(_, texture)| transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, read)).collect();
                sent_hosted = textures.iter().map(|(h, _)| (*h).clone()).collect();
                batch.mark_tex_gpu();
                let list = batch.open(self, "no host list for the texture events' uploads");
                // SAFETY: `list` is open on this thread's allocator; textures
                // and upload buffers stay alive in `PreSubmitPost::TextureDrain`
                // until after `ExecuteCommandLists` succeeds and retires them.
                unsafe {
                    if !to_copy.is_empty() {
                        list.ResourceBarrier(&to_copy);
                    }
                    for upload in &drained.uploads {
                        let Some((buffer, copies)) = upload.copies() else { continue };
                        let Some(texture) = upload.hosted.made() else { continue };
                        for (subresource, footprint) in copies {
                            let to = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(texture),
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                            };
                            let from = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(buffer),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                            };
                            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                        }
                    }
                    if !to_read.is_empty() {
                        list.ResourceBarrier(&to_read);
                    }
                }
            }
            if !sent_hosted.is_empty() || !drained.uploads.is_empty() || !drained.mirrors.is_empty() {
                batch.push_post(PreSubmitPost::TextureDrain {
                    sent: sent_hosted,
                    uploads: drained.uploads,
                    mirrors: drained.mirrors,
                });
            }
            return;
        }
        if !drained.uploads.is_empty() {
            // (Its textures are the title's streamed ones, named by views
            // in heaps: not tracked per flight.)
            self.graphics_send(crate::queues::SEND_EVENT_TEXTURES, |_| false);
            let read = crate::texevents::shader_read();
            let Some((lease, list)) = self.small_list() else {
                fail(format_args!("no host list for the texture events' uploads"));
            };
            crate::cardzones::layer(&list, true, "layer: texture uploads");
            // Each texture moves once to the copy state and once out of it,
            // however many uploads of it the drain has.
            let mut seen = std::collections::BTreeSet::new();
            // (Each with its texture, made here if neither the texture
            // thread nor a slot needed it yet; one the host had no memory
            // for has no copy and no state.)
            let textures: Vec<(&crate::texevents::Hosted, &ID3D12Resource)> = drained
                .uploads
                .iter()
                .map(|u| &*u.hosted)
                .filter(|h| seen.insert(std::ptr::from_ref(*h) as usize))
                .filter_map(|h| Some((h, h.texture(crate::texevents::Maker::Drain)?)))
                .collect();
            let to_copy: Vec<D3D12_RESOURCE_BARRIER> = textures
                .iter()
                .filter(|(h, _)| h.ready())
                .map(|(_, texture)| transition(texture, read, D3D12_RESOURCE_STATE_COPY_DEST))
                .collect();
            let to_read: Vec<D3D12_RESOURCE_BARRIER> =
                textures.iter().map(|(_, texture)| transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, read)).collect();
            // SAFETY: the list's last submission finished; live textures and
            // upload buffers (retired below, held by the drain until then),
            // footprints inside them.
            let sent = unsafe {
                (|| -> windows::core::Result<()> {
                    if !to_copy.is_empty() {
                        list.ResourceBarrier(&to_copy);
                    }
                    for upload in &drained.uploads {
                        let Some((buffer, copies)) = upload.copies() else { continue };
                        let Some(texture) = upload.hosted.made() else { continue };
                        for (subresource, footprint) in copies {
                            let to = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(texture),
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                            };
                            let from = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(buffer),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                            };
                            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                        }
                    }
                    if !to_read.is_empty() {
                        list.ResourceBarrier(&to_read);
                    }
                    crate::cardzones::layer_close(&list);
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        list.Close()?;
                        self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                        Ok(())
                    })?;
                    Ok(())
                })()
            };
            if let Err(e) = sent {
                fail(format_args!("the texture events' uploads could not be sent ({e})"));
            }
            for (h, _) in &textures {
                h.set_sent(number);
            }
            keep_small(number, (lease, list), Vec::new());
            self.card_sent(crate::queues::GRAPHICS);
        }
        // Until this submission has finished (it is counted started).
        for upload in drained.uploads {
            if let Some(buffer) = upload.buffer() {
                retire(buffer);
            }
        }
        for handle in drained.mirrors {
            crate::descriptor::mirror_now(handle);
        }
    }

    /// [`Host::texture_send`]'s part for the mip handles (`crate::mips`):
    /// one list makes their queued uploads and card copies in the order
    /// they were queued, each texture moved to the copy state it needs
    /// (destination, or source for a card copy) from the state the last op
    /// left it in (one never drained is in the copy-destination state, one
    /// drained in its resting state, `crate::texevents::Hosted::rest`), and
    /// every texture of the list to its resting state at its end. A texture
    /// that became a handle's
    /// is recorded as copied ahead of this submission, becomes the handle's
    /// entry if it waited behind it (`crate::texevents::handle_shows`:
    /// exchanged while no drain had sent it), and the slots
    /// showing the handle are made again ([`crate::texevents::hold`] keeps
    /// each on its old texture until the new one's copies run before every
    /// list that can read it).
    fn mips_send(&self, number: u64, batch: Option<&mut PreSubmitBatch>) {
        use crate::mips::Op;
        use crate::texevents::Hosted;
        // The kept textures' look at the card's memory, once a submission.
        crate::mips::submission();
        let ops = crate::mips::take();
        if ops.is_empty() {
            return;
        }
        let _zone = larp_tracy::zone!("mips: the handles' copies");
        struct Seen {
            hosted: std::sync::Arc<Hosted>,
            texture: ID3D12Resource,
            state: D3D12_RESOURCE_STATES,
        }
        // (A texture the host had no memory for has no copy and no state.)
        fn find(seen: &mut Vec<Seen>, hosted: &std::sync::Arc<Hosted>) -> Option<usize> {
            if let Some(i) = seen.iter().position(|s| std::sync::Arc::ptr_eq(&s.hosted, hosted)) {
                return Some(i);
            }
            let texture = hosted.texture(crate::texevents::Maker::Drain)?.clone();
            let state = if hosted.ready() { hosted.rest() } else { D3D12_RESOURCE_STATE_COPY_DEST };
            seen.push(Seen { hosted: hosted.clone(), texture, state });
            Some(seen.len() - 1)
        }
        fn move_to(seen: &mut [Seen], i: usize, state: D3D12_RESOURCE_STATES, barriers: &mut Vec<D3D12_RESOURCE_BARRIER>) {
            if seen[i].state != state {
                barriers.push(transition(&seen[i].texture, seen[i].state, state));
                seen[i].state = state;
            }
        }
        self.graphics_send(crate::queues::SEND_MIP_HANDLES, |_| false);
        if let Some(batch) = batch {
            batch.mark_tex_gpu();
            let list = batch.open(self, "no host list for the mip handles' copies");
            let mut seen: Vec<Seen> = Vec::new();
            let mut shows = Vec::new();
            let mut buffers = Vec::new();
            // SAFETY: `list` is open on this thread's allocator; textures and
            // upload buffers stay alive in `PreSubmitPost::Mips` until after
            // `ExecuteCommandLists` succeeds and retires them.
            unsafe {
                let mut barriers = Vec::new();
                for op in &ops {
                    match op {
                        Op::Upload { into, buffer, copies } => {
                            buffers.push(buffer.clone());
                            let Some(i) = find(&mut seen, into) else { continue };
                            move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                            if !barriers.is_empty() {
                                list.ResourceBarrier(&std::mem::take(&mut barriers));
                            }
                            for &(subresource, footprint) in copies {
                                let to = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&seen[i].texture),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                                };
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(buffer.resource()),
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                                };
                                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                            }
                        }
                        Op::Copy { from, into, subresources } => {
                            let (Some(f), Some(i)) = (find(&mut seen, from), find(&mut seen, into)) else {
                                continue;
                            };
                            move_to(&mut seen, f, D3D12_RESOURCE_STATE_COPY_SOURCE, &mut barriers);
                            move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                            if !barriers.is_empty() {
                                list.ResourceBarrier(&std::mem::take(&mut barriers));
                            }
                            for &(source, destination) in subresources {
                                let to = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&seen[i].texture),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: destination },
                                };
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&seen[f].texture),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: source },
                                };
                                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                            }
                        }
                        Op::Shows { handle, hosted } => {
                            let _ = find(&mut seen, hosted);
                            shows.push((*handle, hosted.clone()));
                        }
                    }
                }
                for i in 0..seen.len() {
                    let rest = seen[i].hosted.rest();
                    move_to(&mut seen, i, rest, &mut barriers);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
            }
            batch.push_post(PreSubmitPost::Mips {
                seen: seen.into_iter().map(|s| s.hosted).collect(),
                shows,
                buffers,
            });
            return;
        }
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list for the mip handles' copies"));
        };
        crate::cardzones::layer(&list, true, "layer: mip handles' copies");
        let mut seen: Vec<Seen> = Vec::new();
        let mut shows = Vec::new();
        let mut buffers = Vec::new();
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held until then), footprints and
        // subresources inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                let mut barriers = Vec::new();
                for op in &ops {
                    match op {
                        Op::Upload { into, buffer, copies } => {
                            buffers.push(buffer.clone());
                            let Some(i) = find(&mut seen, into) else { continue };
                            move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                            if !barriers.is_empty() {
                                list.ResourceBarrier(&std::mem::take(&mut barriers));
                            }
                            for &(subresource, footprint) in copies {
                                let to = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&seen[i].texture),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                                };
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(buffer.resource()),
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                                };
                                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                            }
                        }
                        Op::Copy { from, into, subresources } => {
                            let (Some(f), Some(i)) = (find(&mut seen, from), find(&mut seen, into)) else {
                                continue;
                            };
                            move_to(&mut seen, f, D3D12_RESOURCE_STATE_COPY_SOURCE, &mut barriers);
                            move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                            if !barriers.is_empty() {
                                list.ResourceBarrier(&std::mem::take(&mut barriers));
                            }
                            for &(source, destination) in subresources {
                                let to = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&seen[i].texture),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: destination },
                                };
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&seen[f].texture),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: source },
                                };
                                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                            }
                        }
                        Op::Shows { handle, hosted } => {
                            let _ = find(&mut seen, hosted);
                            shows.push((*handle, hosted.clone()));
                        }
                    }
                }
                for i in 0..seen.len() {
                    let rest = seen[i].hosted.rest();
                    move_to(&mut seen, i, rest, &mut barriers);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                crate::cardzones::layer_close(&list);
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("the mip handles' copies could not be sent ({e})"));
        }
        for s in &seen {
            s.hosted.drained();
        }
        for (handle, hosted) in &shows {
            hosted.set_sent(number);
            // One exchanged with no drain's copies behind it waited behind
            // the handle's entry: it is the entry from here on, before the
            // handle's slots are made again below.
            crate::texevents::handle_sent(*handle, hosted);
        }
        // A loaded handle's upload is on the queue ahead of anything
        // sent from here on (`crate::mips::level_image`); batched under one `MIPS` lock.
        if !shows.is_empty() {
            let handles: Vec<u64> = shows.iter().map(|(h, _)| *h).collect();
            crate::mips::sent_batch(&handles);
        }
        keep_small(number, (lease, list), Vec::new());
        self.card_sent(crate::queues::GRAPHICS);
        // Until this submission has finished (it is counted started).
        for buffer in buffers {
            retire(buffer);
        }
        drop(seen);
        drop(ops);
        for (handle, _) in shows {
            let slots = crate::texevents::slots_showing(handle);
            crate::mips::remade(slots.len() as u64);
            for slot in slots {
                crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
            }
        }
    }

    /// Ahead of submission `number`'s lists: the uploads of
    /// `crate::texevents` into title texture objects' host copies (the
    /// video planes). One list takes each texture from the layouts the
    /// lists submitted so far left it in to the copy destination layout
    /// where those do not hold a copy's write (`crate::barriers::bracket`),
    /// copies every upload in event order, and takes it back.
    fn object_send(&self, number: u64, batch: Option<&mut PreSubmitBatch>) {
        let _zone = larp_tracy::zone!("object_send");
        let uploads = crate::texevents::take_objects();
        if uploads.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_OBJECT_TEXTURES, |t| uploads.iter().any(|u| t.textures.contains_key(&(std::sync::Arc::as_ptr(&u.host) as usize))));
        // Each texture is taken once to the copy layout and once out of it.
        let mut seen = std::collections::BTreeSet::new();
        let mut to_copy = Vec::new();
        let mut back = Vec::new();
        for u in &uploads {
            if !seen.insert(std::sync::Arc::as_ptr(&u.host) as usize) {
                continue;
            }
            let (there, from) = crate::barriers::bracket(&u.host, crate::barriers::ACCESS_COPY_DEST);
            to_copy.extend(there);
            back.extend(from);
        }
        if let Some(batch) = batch {
            let list = batch.open(self, "no host list for the texture events' uploads into texture objects");
            // SAFETY: `list` is open on this thread's allocator; textures and
            // upload buffers stay alive in `PreSubmitPost::ObjectUploads` until
            // after `ExecuteCommandLists` succeeds and retires them.
            unsafe {
                crate::barriers::record_textures(list, &to_copy);
                for u in &uploads {
                    for &(subresource, footprint) in &u.copies {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&u.host.texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(u.buffer.resource()),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
                crate::barriers::record_textures(list, &back);
            }
            batch.push_post(PreSubmitPost::ObjectUploads(uploads));
            return;
        }
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list for the texture events' uploads into texture objects"));
        };
        crate::cardzones::layer(&list, true, "layer: uploads into texture objects");
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held until then), footprints
        // inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                crate::barriers::record_textures(&list, &to_copy);
                for u in &uploads {
                    for &(subresource, footprint) in &u.copies {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&u.host.texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(u.buffer.resource()),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
                crate::barriers::record_textures(&list, &back);
                crate::cardzones::layer_close(&list);
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("the texture events' uploads into texture objects could not be sent ({e})"));
        }
        keep_small(number, (lease, list), Vec::new());
        self.card_sent(crate::queues::GRAPHICS);
        // Until this submission has finished (it is counted started).
        for u in uploads {
            retire(u.buffer);
            retire(u.host);
        }
    }

    /// Lists of ours just went to host queue `queue`: the clock's signal
    /// goes behind them, and that queue's idle stretch, if one was under
    /// way, ends here, with the card's if the other queue was idle too
    /// ([`CARD_CLOCK_US`]).
    fn card_sent(&self, queue: usize) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let _host = crate::submitzones::within(crate::submitzones::Kind::Host);
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sent[queue] += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queues[queue].Signal(&clock.fences[queue], state.sent[queue]) };
        if state.idle[queue].take().is_some() {
            if let Some((since, worked_then)) = state.none.take() {
                CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
                CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
            }
            clock_both(&mut state);
        }
        drop(state);
        clock.sent[queue].notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: off; the compare pass could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        let source = CARD_COMPARE_WIDE;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        let compiled = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = compiled {
            if let Some(errors) = errors {
                let text = unsafe {
                    std::slice::from_raw_parts(
                        errors.GetBufferPointer().cast::<u8>(),
                        errors.GetBufferSize(),
                    )
                };
                tracing::warn!("card compare: its shader did not compile: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.own_pair().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(Pool::ReadBack, RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        let root = card_compare_root_signature(&self.device)?;
        // SAFETY: the blob's own bytes.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
                inflight: if inflight_fetch() { self.make_card_inflight(RESULTS) } else { None },
            })
        }
    }

    /// [`CardInflight`] for `results` bytes of the compare's results; `None`
    /// (and the old fetch) if the shader or the memory cannot be had.
    fn make_card_inflight(&self, results: u64) -> Option<CardInflight> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let made = (|| -> windows::core::Result<CardInflight> {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names live through the call; the out
            // pointer is ours.
            unsafe {
                D3DCompile(
                    CARD_FETCH.as_ptr().cast(),
                    CARD_FETCH.len(),
                    windows::core::s!("card fetch in flight"),
                    None,
                    None,
                    windows::core::s!("main"),
                    windows::core::s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    None,
                )?;
            }
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let slots = inflight_slots(INFLIGHT_FETCH_BYTES);
            let (table, table_data) =
                self.shared_buffer(Pool::ReadBack, 4 + results).ok_or_else(windows::core::Error::empty)?;
            name(&table, || "card fetch in flight: tickets".into());
            let fetched_bytes = u64::from(slots) * INFLIGHT_SLOT;
            let (fetched, fetched_data) =
                self.shared_buffer(Pool::ReadBack, fetched_bytes).ok_or_else(windows::core::Error::empty)?;
            name(&fetched, || "card fetch in flight: pieces".into());
            // SAFETY: the mapping holds the counter; nothing of ours ran
            // on the card with it yet.
            unsafe { table_data.cast::<u32>().write_volatile(0) };
            let root = card_fetch_root_signature(&self.device)?;
            // SAFETY: the blob's own bytes.
            unsafe {
                let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
                let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
                Ok(CardInflight {
                    root,
                    pso,
                    table: (table, table_data as usize, 4 + results),
                    fetched: (fetched, fetched_data as usize, slots),
                    landed: 0,
                    brought: Vec::new(),
                })
            }
        })();
        match made {
            Ok(inflight) => {
                tracing::debug!(
                    slots = inflight.fetched.2,
                    "card copies' pieces: flagged ones are fetched inside their flights"
                );
                Some(inflight)
            }
            Err(e) => {
                tracing::warn!(error = %e, "card copies' pieces: no fetch inside flights; they are fetched after their flight lands");
                None
            }
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`late`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `crate::shadow`'s notes on the relay).
    fn card_before(
        &self,
        runs: &[&HostList],
        flown: bool,
        number: u64,
        pre_batch: bool,
        pre: &mut Option<PreSubmitBatch>,
        hitch_on: bool,
    ) -> Option<CardPlan> {
        let _zone = larp_tracy::zone!("card_before: copies in the card's memory up");
        use std::sync::Arc;
        // The ranges this submission's shaders may write, per copy.
        let mut declared: Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> = Vec::new();
        for list in runs {
            for step in &list.deferred().copies {
                if let Step::GpuWrite(shadow, address, len) = step
                    && shadow.carded()
                {
                    let range = (*address, *address + *len);
                    match declared.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                        Some((_, ranges)) => {
                            if !ranges.contains(&range) {
                                ranges.push(range);
                            }
                        }
                        None => declared.push((shadow.clone(), vec![range])),
                    }
                }
            }
            // What the list's card copies write ([`copy_late`]).
            for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                if !shadow.carded() {
                    continue;
                }
                let range = (*address, *address + *len);
                match declared.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    Some((_, ranges)) => {
                        if !ranges.contains(&range) {
                            ranges.push(range);
                        }
                    }
                    None => declared.push((shadow.clone(), vec![range])),
                }
            }
        }
        // The compute flights in the air the sends below go behind
        // ([`Host::graphics_send`]): the newest, and the host copies they
        // name (`None`: one of them is not known). Taken before the order of
        // the queue is held, which the line's lock must not be taken under.
        let air = self
            .flights(crate::queues::COMPUTE, 0, |flights, waited| {
                let live: Vec<_> = flights.iter().filter(|f| f.0 > waited).collect();
                let latest = live.last()?.0;
                let mut named: Option<FastSet<usize>> = Some(FastSet::default());
                for (_, t) in &live {
                    match (t, named.as_mut()) {
                        (Some(t), Some(n)) => n.extend(
                            t.held.iter().chain(t.reads.keys()).chain(t.writes.keys()).chain(t.steps.keys()).chain(t.card.iter()).copied(),
                        ),
                        _ => named = None,
                    }
                }
                Some((latest, named))
            })
            .flatten();
        // The submission's copies between host copies ([`copy_late`],
        // [`refresh_late`]). Taken from TLS before `QUEUE_ORDER` / `CARD_WORK`.
        let copies = CARD_COPIES.with(|c| std::mem::take(&mut *c.borrow_mut()));
        // Declared before `order` and `work_guard` so any unused pre-acquired
        // `Small` lists are closed and returned *after* both locks are dropped.
        struct UnusedSmalls([Option<Small>; 2]);
        impl Drop for UnusedSmalls {
            fn drop(&mut self) {
                for slot in &mut self.0 {
                    if let Some(small) = slot.take() {
                        return_unused_small(small);
                    }
                }
            }
        }
        let mut pre_sync = UnusedSmalls([None, None]);
        if pre_batch {
            let has_dirty = crate::shadow::card_has_dirty();
            if declared.is_empty() && !has_dirty && copies.is_empty() {
                return None;
            }
            // Pre-acquire graphics copy lists outside `QUEUE_ORDER` and
            // `CARD_WORK` so no D3D12 allocator reset/creation ever runs under
            // those locks.
            let want_dirty = has_dirty || !declared.is_empty();
            if want_dirty || !copies.is_empty() {
                let Some(first) = self.small_list() else {
                    fail(format_args!("no host list to bring host copies in the card's memory up to date"));
                };
                pre_sync.0[0] = Some(first);
            }
            if want_dirty && !copies.is_empty() {
                let Some(second) = self.small_list() else {
                    fail(format_args!("no host list for copies between host copies on the card"));
                };
                pre_sync.0[1] = Some(second);
            }
            // `card_before` has GPU work to submit on `GRAPHICS`; flush any
            // deferred `PreSubmitBatch` here (outside `QUEUE_ORDER`/`CARD_WORK`)
            // so `small_send` / texture uploads execute strictly ahead of it.
            if let Some(batch) = pre.take() {
                batch.flush(self, number, hitch_on);
            }
        }
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = late().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let mut dirty = crate::shadow::card_dirty(sent_as);
        if declared.is_empty() && dirty.is_empty() && copies.is_empty() {
            return None;
        }
        let mut work_guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work_guard.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for (shadow, _) in &declared {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(Pool::Copies, crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        // The sends below behind the compute flights in the air, and
        // marked for the compute queue's lists ([`Host::sends_signal`]).
        if !dirty.is_empty() || !copies.is_empty() {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        if let Some((latest, named)) = &air
            && (!dirty.is_empty() || !copies.is_empty())
        {
            let key = |s: &Arc<crate::shadow::Shadow>| Arc::as_ptr(s) as usize;
            let touches = named.as_ref().is_none_or(|n| {
                dirty.iter().map(|(s, _)| key(s)).any(|k| n.contains(&k))
                    || copies.iter().any(|c| n.contains(&key(&c.src)) || n.contains(&key(&c.dst)))
            });
            let why = if touches { crate::queues::WHY_SEND } else { crate::queues::WHY_UNTOLD };
            if self.order(crate::queues::GRAPHICS, *latest, why) && !touches {
                crate::queues::untold_send(crate::queues::SEND_COPIES);
            }
        }
        // A copy between host copies may write or read a buffer the copy
        // queue was sent bytes for (a taken buffer's copy, a buffer
        // object's): the graphics queue, which runs them, goes behind
        // those first, as the submission's lists do.
        if !copies.is_empty() {
            self.behind_copies(crate::queues::GRAPHICS);
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        // SAFETY: `list` is open on a live allocator; `dirty` and `whole`
        // shadows and `work`'s root/PSO/differs stay alive until after the
        // submission finishes.
        let record_dirty = |list: &ID3D12GraphicsCommandList| unsafe {
            let copy_ranges = |shadow: &crate::shadow::Shadow, staging: &ID3D12Resource, ranges: &[(usize, usize)]| {
                for &(a, b) in ranges {
                    list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                    crate::shadow::CARD_STATS[0].fetch_add((b - a) as u64, Ordering::Relaxed);
                }
                crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
            };
            // All copies first, then one barrier, then all passes.
            let mut barriers = Vec::new();
            for (shadow, ranges) in &dirty {
                let Some((staging, before, _)) = shadow.card_sides() else {
                    continue;
                };
                copy_ranges(shadow, staging, ranges);
                if before.is_some() && !ranges.is_empty() {
                    barriers.push(transition(
                        &shadow.buffer,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ));
                }
            }
            if !barriers.is_empty() {
                list.ResourceBarrier(&barriers);
            }
            for (shadow, ranges) in &dirty {
                let Some((_, before, size)) = shadow.card_sides() else {
                    continue;
                };
                let Some(before) = before else {
                    continue;
                };
                // No twin (it cost the card the copy's size again,
                // 399 MB in one run): `before` holds a 128-bit hash
                // of each 64 KiB piece. The pieces just sent up are
                // hashed again, all of them the first time; the
                // compare after the lists hashes the declared
                // pieces and flags those whose hash is another.
                list.SetComputeRootSignature(&work.root);
                list.SetPipelineState(&work.pso);
                list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                let runs: Vec<crate::shadow::CardSpan> = if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                    vec![shadow.card_run(0, usize::MAX)]
                } else {
                    ranges.iter().map(|&(a, b)| shadow.card_run(a, b)).collect()
                };
                CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                for run in runs {
                    let constants = [run.first, run.skew, size as u32, run.pieces, 0, 0];
                    list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                    list.Dispatch(run.pieces, 1, 1);
                }
            }
        };
        // SAFETY: `list` is open on a live allocator; `copies` buffers stay
        // alive in `plan._synced` until the flight lands, and ranges were
        // validated when planned.
        let record_copies = |list: &ID3D12GraphicsCommandList| unsafe {
            for c in &copies {
                list.CopyBufferRegion(&c.dst.buffer, c.to, &c.src.buffer, c.from, c.len);
            }
        };
        if pre_batch {
            let coalesce_dirty_and_copies = !dirty.is_empty()
                && !copies.is_empty()
                && !keys_overlap(
                    dirty.iter().map(|(s, _)| Arc::as_ptr(s) as usize),
                    copies.iter().map(|c| (Arc::as_ptr(&c.src) as usize, Arc::as_ptr(&c.dst) as usize)),
                );
            if coalesce_dirty_and_copies {
                let Some((lease, list)) = pre_sync.0[0].take() else {
                    fail(format_args!("no pre-acquired host list to bring host copies in the card's memory up to date"));
                };
                crate::cardzones::layer(&list, true, "layer: card copies brought up to date");
                record_dirty(&list);
                record_copies(&list);
                crate::cardzones::layer_close(&list);
                // SAFETY: `list` is open on this thread's allocator; buffers
                // stay alive in `plan._synced` until submission `number` finishes.
                let recorded = unsafe {
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        list.Close()?;
                        self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                        Ok(())
                    })
                };
                if let Err(e) = recorded {
                    fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
                }
                self.card_sent(crate::queues::GRAPHICS);
                keep_small(number, (lease, list), Vec::new());
            } else {
                if !dirty.is_empty() {
                    let Some((lease, list)) = pre_sync.0[0].take() else {
                        fail(format_args!("no pre-acquired host list to bring host copies in the card's memory up to date"));
                    };
                    crate::cardzones::layer(&list, true, "layer: card copies brought up to date");
                    record_dirty(&list);
                    crate::cardzones::layer_close(&list);
                    // SAFETY: `list` is open on this thread's allocator; buffers
                    // stay alive in `plan._synced` until submission `number` finishes.
                    let recorded = unsafe {
                        crate::submitzones::host(|| -> windows::core::Result<()> {
                            list.Close()?;
                            self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                            Ok(())
                        })
                    };
                    if let Err(e) = recorded {
                        fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
                    }
                    self.card_sent(crate::queues::GRAPHICS);
                    keep_small(number, (lease, list), Vec::new());
                }
                if !copies.is_empty() {
                    let Some((lease, list)) = pre_sync.0[1].take().or_else(|| pre_sync.0[0].take()) else {
                        fail(format_args!("no pre-acquired host list for copies between host copies on the card"));
                    };
                    crate::cardzones::layer(&list, true, "layer: copies between card copies");
                    record_copies(&list);
                    crate::cardzones::layer_close(&list);
                    // SAFETY: `list` is open on this thread's allocator; buffers
                    // stay alive in `plan._synced` until submission `number` finishes.
                    let recorded = unsafe {
                        crate::submitzones::host(|| -> windows::core::Result<()> {
                            list.Close()?;
                            self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                            Ok(())
                        })
                    };
                    if let Err(e) = recorded {
                        fail(format_args!("copies between host copies on the card could not be sent ({e})"));
                    }
                    self.card_sent(crate::queues::GRAPHICS);
                    keep_small(number, (lease, list), Vec::new());
                }
            }
        } else {
            if !dirty.is_empty() {
                let Some(sync) = work.sync.pop().or_else(|| self.own_pair()) else {
                    fail(format_args!("no host list to bring host copies in the card's memory up to date"));
                };
                let (allocator, list) = &sync;
                // SAFETY: the list's last run finished (it ran ahead of a
                // submission that was waited for, and came back after that);
                // live buffers, and the ranges lie in them.
                let recorded = unsafe {
                    (|| -> windows::core::Result<()> {
                        crate::submitzones::host(|| -> windows::core::Result<()> {
                            allocator.Reset()?;
                            list.Reset(allocator, None)
                        })?;
                        crate::cardzones::layer(list, true, "layer: card copies brought up to date");
                        record_dirty(list);
                        crate::cardzones::layer_close(list);
                        crate::submitzones::host(|| -> windows::core::Result<()> {
                            list.Close()?;
                            self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                            Ok(())
                        })?;
                        Ok(())
                    })()
                };
                if let Err(e) = recorded {
                    fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
                }
                self.card_sent(crate::queues::GRAPHICS);
                used.push((false, sync));
            }
            // Behind the send-up, in a list of their own (every buffer starts
            // it in the common state and is in one state there: a copy's
            // source, or its destination): the copies between host copies,
            // behind the flights' shader writes (the graphics queue's by its
            // order, the compute queue's by the wait above), ahead of the
            // submission's lists.
            if !copies.is_empty() {
                let Some(sync) = work.sync.pop().or_else(|| self.own_pair()) else {
                    fail(format_args!("no host list for copies between host copies on the card"));
                };
                let (allocator, list) = &sync;
                // SAFETY: as for the send-up's list; the ranges lie in the
                // buffers (checked when they were planned).
                let recorded = unsafe {
                    (|| -> windows::core::Result<()> {
                        crate::submitzones::host(|| -> windows::core::Result<()> {
                            allocator.Reset()?;
                            list.Reset(allocator, None)
                        })?;
                        crate::cardzones::layer(list, true, "layer: copies between card copies");
                        record_copies(list);
                        crate::cardzones::layer_close(list);
                        crate::submitzones::host(|| -> windows::core::Result<()> {
                            list.Close()?;
                            self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                            Ok(())
                        })?;
                        Ok(())
                    })()
                };
                if let Err(e) = recorded {
                    fail(format_args!("copies between host copies on the card could not be sent ({e})"));
                }
                self.card_sent(crate::queues::GRAPHICS);
                used.push((false, sync));
            }
        }
        // The copies' buffers live until the flight lands.
        let held: Vec<Arc<crate::shadow::Shadow>> = copies.into_iter().flat_map(|c| [c.src, c.dst]).collect();
        drop(order);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).chain(held).collect(),
            lists: used,
            sent_as,
            inflight: false,
            inflight_landed: 0,
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        let mut at = work.taken;
        for (shadow, ranges) in &declared {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at,
                    compared,
                });
                if compared {
                    at += span.pieces;
                }
            }
        }
        work.taken = at;
        work.out += 1;
        let any_compared = plan.ranges.iter().any(|r| r.compared);
        if any_compared {
            let root = work.root.clone();
            let pso = work.pso.clone();
            let differs_gpu = unsafe { work.differs.0.GetGPUVirtualAddress() };
            let inflight_handles = flown.then(|| {
                work.inflight.as_ref().map(|inf| {
                    // SAFETY: plain GPU VA queries on live buffers owned by `CARD_WORK`.
                    let (table_gpu, fetched_gpu) = unsafe {
                        (inf.table.0.GetGPUVirtualAddress(), inf.fetched.0.GetGPUVirtualAddress())
                    };
                    (inf.root.clone(), inf.pso.clone(), table_gpu, fetched_gpu, inf.landed, inf.fetched.2)
                })
            }).flatten();
            let record_check = |list: &ID3D12GraphicsCommandList, plan: &mut CardPlan| -> windows::core::Result<ID3D12CommandList> {
                // SAFETY: `list` is open on a live allocator; buffers and root
                // signatures stay alive until after submission `number` finishes.
                unsafe {
                    crate::cardzones::layer(list, false, "layer: compare of card copies");
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    list.SetComputeRootSignature(&root);
                    list.SetPipelineState(&pso);
                    list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let Some((_, Some(before), size)) = r.shadow.card_sides() else {
                            continue;
                        };
                        let store = flown;
                        let constants = [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, if store { 2 } else { 1 }];
                        list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        list.Dispatch(r.span.pieces, 1, 1);
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    // The fetch inside the flight (`inflight_fetch`): behind
                    // every compare of the list, the pieces they flagged go
                    // to slots in the PC's memory.
                    if let Some((ref inf_root, ref inf_pso, table_gpu, fetched_gpu, landed, fetched_slots)) = inflight_handles {
                        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(None),
                                }),
                            },
                        }]);
                        list.SetComputeRootSignature(inf_root);
                        list.SetPipelineState(inf_pso);
                        list.SetComputeRootUnorderedAccessView(2, differs_gpu);
                        list.SetComputeRootUnorderedAccessView(3, table_gpu);
                        list.SetComputeRootUnorderedAccessView(4, fetched_gpu);
                        let mut every = true;
                        for r in plan.ranges.iter().filter(|r| r.compared) {
                            let Some((_, Some(_), size)) = r.shadow.card_sides() else {
                                every = false;
                                continue;
                            };
                            let groups = r.span.pieces.clamp(1, 65535);
                            let constants =
                                [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, landed, fetched_slots, groups];
                            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                            list.Dispatch(groups, 1, 1);
                        }
                        plan.inflight = every;
                        plan.inflight_landed = landed;
                    }
                    crate::cardzones::layer_close(list);
                    list.Close()?;
                    list.cast()
                }
            };
            if pre_batch {
                // Release `CARD_WORK` before calling `small_list()` and
                // recording `check` so no D3D12 reset/creation runs under lock.
                drop(work_guard);
                let Some((lease, list)) = self.small_list() else {
                    fail(format_args!("no host list for the compare of host copies in the card's memory"));
                };
                match record_check(&list, &mut plan) {
                    Ok(cmd) => {
                        plan.check = Some(cmd);
                        keep_small(number, (lease, list), Vec::new());
                    }
                    Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
                }
            } else {
                let Some(check) = work.check.pop().or_else(|| self.own_pair()) else {
                    fail(format_args!("no host list for the compare of host copies in the card's memory"));
                };
                let (allocator, list) = &check;
                // SAFETY: the list's last run finished (its submission was
                // waited for, and it came back after that).
                let reset = unsafe {
                    allocator.Reset().and_then(|()| list.Reset(allocator, None))
                };
                match reset.and_then(|()| record_check(list, &mut plan)) {
                    Ok(list) => plan.check = Some(list),
                    Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
                }
                plan.lists.push((true, check));
            }
        }
        Some(plan)
    }

    /// With [`late`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !late() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let list = self.own_pair()?;
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                fence,
                event,
                sent: 0,
                buffer: None,
            })
        }
    }

    /// Copies subresources of `texture` (in a state a copy reads, with no
    /// move) into a read-back buffer at their footprints (`parts`, offsets
    /// from the buffer's start; `total` its bytes), on the graphics queue
    /// behind everything sent to it so far, with a list, a fence and an
    /// event of the layer's own (one such read at a time), and waits for it:
    /// the buffer's bytes. The layer's fences and submission numbers are
    /// not touched; the card's clock hears of the list as of any of ours.
    /// For `crate::mips::level_image`, on the thread that asks.
    pub(crate) fn read_now(
        &self,
        texture: &ID3D12Resource,
        parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
        total: u64,
    ) -> Option<Vec<u8>> {
        struct Own {
            list: Prelude,
            fence: ID3D12Fence,
            event: HANDLE,
            sent: u64,
        }
        // SAFETY: D3D12 objects and an event handle, used under the lock.
        unsafe impl Send for Own {}
        static OWN: Mutex<Option<Own>> = Mutex::new(None);
        let _zone = larp_tracy::zone!("mips: a level read back");
        let mut own = OWN.lock().unwrap_or_else(|e| e.into_inner());
        if own.is_none() {
            let list = self.own_pair()?;
            // SAFETY: plain objects of our own.
            *own = unsafe {
                let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Own { list, fence, event, sent: 0 })
            };
        }
        let o = own.as_mut()?;
        let buffer = self.read_back_buffer(Pool::ReadBack, total)?;
        o.sent += 1;
        let ((allocator, list), fence, event, sent) = (&o.list, &o.fence, o.event, o.sent);
        // SAFETY: the list's last run was waited for under this lock; a live
        // texture and buffer, footprints inside the buffer, subresources of
        // the texture; the fence and the event are ours.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                for (sub, footprint) in parts {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *sub },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                list.Close()?;
                let graphics = &self.queues[crate::queues::GRAPHICS];
                graphics.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>()?)]);
                graphics.Signal(fence, sent)?;
                self.card_sent(crate::queues::GRAPHICS);
                fence.SetEventOnCompletion(sent, event)?;
                let _waiting = larp_tracy::zone!("wait: the card (a level read back)");
                WaitForSingleObject(event, INFINITE);
                Ok(())
            })()
        };
        if let Err(e) = ran {
            tracing::warn!(error = %e, "mips: a level could not be read back from the card");
            return None;
        }
        let mut data = std::ptr::null_mut();
        let read = D3D12_RANGE { Begin: 0, End: total as usize };
        let written = D3D12_RANGE::default();
        // SAFETY: a read-back buffer of `total` bytes the card has written
        // and finished with; mapped for reading, copied, unmapped with
        // nothing written.
        unsafe {
            buffer.Map(0, Some(&raw const read), Some(&mut data)).ok()?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), total as usize).to_vec();
            buffer.Unmap(0, Some(&raw const written));
            Some(bytes)
        }
    }

    /// [`late`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up.
    ///
    /// With [`inflight_fetch`] the pieces are first looked for where the
    /// flights' own compare lists put them ([`Host::relay_card_inflight`]);
    /// only a landing that cannot take them from there fetches, as here.
    fn relay_card_back(&self, plans: &[&CardPlan], fetch: &mut Option<RelayFetch>) {
        let _zone = larp_tracy::zone!("relay: card copies back");
        if inflight_fetch() {
            let landed = self.relay_card_inflight(plans);
            inflight_tickets_landed(plans);
            if landed {
                return;
            }
        }
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let Some((differs, dwords)) = differs {
            // SAFETY: the mapping of the results. The compares of these
            // plans have run, and their dwords are given to no other plan
            // before these are done with (`card_done`).
            let differs = unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) };
            let mut seen = std::collections::HashSet::new();
            for plan in plans {
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| d != 0);
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, flagged)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in &plan.ranges {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        if !fetched.contains(&(copy, r.span.first + p)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && seen.insert((copy, lo, hi)) {
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if pieces.is_empty() {
            if inflight_fetch() {
                // The next merge may be of a flight in the air now, with
                // bytes from when it ran: only sends up to these plans' are
                // older than it.
                if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
                    crate::shadow::relay_fetched(last);
                }
                return;
            }
            // Nothing to fetch: every send so far is older than the next fetch.
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
            return;
        }
        if inflight_fetch() {
            INFLIGHT_STATS[3].fetch_add(1, Ordering::Relaxed);
        }
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(Pool::ReadBack, size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let waiting = std::time::Instant::now();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in &pieces {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                // In the order of the graphics queue, where every send
                // goes: the sends of title bytes so far are ahead of this
                // fetch, every later one behind it. Behind the compute
                // queue's work sent so far too: the copies it reads may be
                // written there; and the compute queue's lists sent after it
                // go behind it ([`Host::behind_fetch`]), so it never reads
                // a piece a later flight is writing.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                let graphics = &self.queues[crate::queues::GRAPHICS];
                self.order(
                    crate::queues::GRAPHICS,
                    self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire),
                    crate::queues::WHY_SEND,
                );
                graphics.ExecuteCommandLists(&lists);
                graphics.Signal(&fence, sent)?;
                {
                    let mut mark = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
                    let told = mark.as_ref().map_or(0, |m| m.told);
                    *mark = Some(FetchMark { fence: fence.clone(), value: sent, told });
                }
                let after = *order;
                drop(order);
                self.card_sent(crate::queues::GRAPHICS);
                fence.SetEventOnCompletion(sent, event)?;
                let waiting = larp_tracy::zone!("wait: the card (card copies fetched)");
                WaitForSingleObject(event, INFINITE);
                drop(waiting);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})")),
        };
        // This fetch may bring bytes of flights in the air now: their own
        // slots are older than what it puts in the CPU's side there
        // (`relay_card_inflight`). Sends up to `after` are numbered, and the
        // submission numbered `after` may not have its lists on the queue
        // yet; every one before it has (the submission lock).
        if inflight_fetch()
            && after > 1
            && let Some(inflight) = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|w| w.inflight.as_mut())
        {
            inflight.brought.extend(pieces.iter().map(|(shadow, lo, hi, _)| (shadow.clone(), *lo, *hi, after - 1)));
        }
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        // The pieces' guards opened together, copy by copy, before any is
        // put back.
        for chunk in pieces.chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
            chunk[0].0.opening(chunk.iter().map(|(_, lo, hi, _)| (*lo, *hi - *lo)));
        }
        let mut title = Vec::new();
        let mut written = 0;
        for (shadow, lo, hi, at) in &pieces {
            // SAFETY: the mapping of the fetched bytes, `total` of them;
            // the copy into it has run.
            let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
            let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
            written += merged;
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        // Sends up to `after` are of no use to any later merge; with the
        // fetch inside flights only those up to these plans' are
        // (`fallback_fetched_mark`).
        let landed = plans.iter().map(|p| p.sent_as).max();
        crate::shadow::relay_fetched(fallback_fetched_mark(inflight_fetch(), after, landed));
    }

    /// [`Host::relay_card_back`] with [`inflight_fetch`]: the pieces these
    /// plans' compares flagged are taken from the slots their own compare
    /// lists copied them to ([`CARD_FETCH`]) and merged, plan by plan in the
    /// line's order, with no list or wait of ours. `false` (nothing merged)
    /// if any plan cannot land so; the caller then lands them all the old
    /// way, as without the switch.
    ///
    /// The merge's "fetched after" (`Shadow::card_merge_relay`) is the
    /// plan's own `sent_as`. `QUEUE_ORDER` is raised only in
    /// `Host::card_before`, under the submission lock, and that lock is held
    /// until the submission's lists and its compare's list are on the queue
    /// behind its sync list: so when the compare's list ran, the card had
    /// received exactly the sends 1..=`sent_as` of title bytes and no later
    /// one, which is what the merge's skip of later sends asks. (The old
    /// fetch, by contrast, ran whenever it reached the queue, and took the
    /// count at its own ExecuteCommandLists.)
    ///
    /// When a landing goes the old way instead, all of it does: a fetch the
    /// old way brings the card's bytes as they are now, newer than the slots
    /// of plans in the air then, and merging an older slot after it would
    /// put a flight's bytes back over a later flight's. For the same reason
    /// the bytes such a fetch brought (`CardInflight::brought`) are left
    /// out of the slots of flights whose lists were on the queue ahead of
    /// it: the CPU's side holds what the card held after them there. The
    /// rest of their slots is merged, newer than anything merged there
    /// before. (Left out whole, a flight sent before such a fetch would have
    /// had to land the old way, its fetch taking a later count still: one
    /// overflow kept every landing on the old way while flights were in
    /// the air.) Plans land in the line's order, each plan's slot as it was
    /// right behind its own lists, so every merge here is of bytes at least
    /// as new as the CPU's side holds.
    ///
    /// shortcut: all or nothing per landing, and a plan whose pieces overflow
    /// the slots lands the old way for all its pieces, not only the ones
    /// left out.
    fn relay_card_inflight(&self, plans: &[&CardPlan]) -> bool {
        let _zone = larp_tracy::zone!("relay: card copies fetched in flight");
        use std::sync::Arc;
        type Piece = (Arc<crate::shadow::Shadow>, usize, usize, usize, u64);
        let mut pieces: Vec<Piece> = Vec::new();
        {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = work.as_ref() else {
                return false;
            };
            let Some(inflight) = &work.inflight else {
                return false;
            };
            let dwords = (work.differs.2 / 4) as usize;
            // SAFETY: the mappings of the results and the tickets. The
            // compares and fetches of these plans have run, and their dwords
            // are given to no other plan before these are done with
            // (`card_done`).
            let (differs, table) = unsafe {
                (
                    std::slice::from_raw_parts(work.differs.1 as *const u32, dwords),
                    std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords),
                )
            };
            let slots = inflight.fetched.2;
            for plan in plans {
                if plan.ranges.is_empty() {
                    continue;
                }
                if !plan.inflight || plan.ranges.iter().any(|r| !r.compared) {
                    return false;
                }
                // Pieces (copy, number) the compare flagged, with their ticket.
                let mut tickets: std::collections::HashMap<(usize, u32), u32> = std::collections::HashMap::new();
                let mut flags: Vec<(usize, u32, bool)> = Vec::new();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let at = (r.at + p) as usize;
                        let (Some(&flag), Some(&entry)) = (differs.get(at), table.get(at)) else {
                            return false;
                        };
                        if flag != 0 {
                            if entry == INFLIGHT_NONE {
                                return false;
                            }
                            if !inflight_gets_slot(entry, plan.inflight_landed, slots) {
                                INFLIGHT_STATS[2].fetch_add(1, Ordering::Relaxed);
                                return false;
                            }
                            tickets.insert((copy, r.span.first + p), entry);
                        }
                        flags.push((copy, r.span.first + p, flag != 0));
                    }
                }
                let fetched = flagged_pieces(&flags);
                let mut seen = std::collections::HashSet::new();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let piece = r.span.first + p;
                        if !fetched.contains(&(copy, piece)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo >= hi || !seen.insert((copy, lo, hi)) {
                            continue;
                        }
                        let from = inflight_piece_from(&r.span, p);
                        let Some(&k) = tickets.get(&(copy, piece)) else {
                            return false;
                        };
                        if lo < from || (hi - from) as u64 > INFLIGHT_SLOT {
                            return false;
                        }
                        let slot = inflight.fetched.1 + (k % slots) as usize * INFLIGHT_SLOT as usize;
                        // Bytes a fetch the old way brought after this flight ran.
                        let newer: Vec<(usize, usize)> = inflight
                            .brought
                            .iter()
                            .filter(|b| b.3 >= plan.sent_as && Arc::ptr_eq(&b.0, &r.shadow) && b.1 < hi && b.2 > lo)
                            .map(|b| (b.1, b.2))
                            .collect();
                        for (a, b) in crate::shadow::outside(lo, hi, newer) {
                            pieces.push((r.shadow.clone(), a, b, slot + (a - from), plan.sent_as));
                        }
                    }
                }
            }
        }
        // Outside the lock: no slot of these plans is written over before
        // their tickets are landed (`inflight_tickets_landed`, after this).
        let mut title = Vec::new();
        let (mut written, mut bytes) = (0, 0u64);
        for (shadow, lo, hi, at, after) in &pieces {
            // SAFETY: inside the mapping of the slots (checked above); the
            // copy into it ran in the plan's flight, which the card has run.
            let gpu = unsafe { std::slice::from_raw_parts(*at as *const u8, hi - lo) };
            written += shadow.card_merge_relay(*lo, gpu, *after, &mut title);
            bytes += (hi - lo) as u64;
        }
        for plan in plans {
            for r in &plan.ranges {
                crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            }
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        INFLIGHT_STATS[0].fetch_add(pieces.len() as u64, Ordering::Relaxed);
        INFLIGHT_STATS[1].fetch_add(bytes, Ordering::Relaxed);
        // The next merge is of a later plan, or a fetch the old way sent now.
        if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
            crate::shadow::relay_fetched(last);
        }
        true
    }

    /// [`late`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let _zone = larp_tracy::zone!("relay: land flights");
        let landing = std::time::Instant::now();
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayLand);
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    // A removed device's fences read as reached (vkd3d-proton
                    // with its fault report and breadcrumbs off), so these are
                    // every flight the line held, the ones the card finished
                    // before the fault among them: which one it stood in is
                    // not known here, so all are named. (With the fault
                    // report on, fences stay blocked and the wait for the
                    // first unfinished flight names it, [`wait_card`].)
                    say_flights(&flights, "landing at the removal", 3, true);
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<&CardPlan> = flights.iter().filter_map(|f| f.card.as_ref()).collect();
                self.relay_card_back(&plans, fetch);
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                relay_hand_back(&back);
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    release(flight);
                }
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        for item in items {
            match item {
                Late::Run(mut flight) => {
                    last = flight.number;
                    for (run, &i) in flight.order.iter().enumerate() {
                        crate::cardzones::layers_landed(&mut flight.layers, run, flight.sent_at);
                        read_backs(flight.lists[i].host());
                        crate::cardzones::landed(flight.queue, flight.lists[i].host(), flight.sent_at);
                    }
                    crate::cardzones::layers_landed(&mut flight.layers, usize::MAX, flight.sent_at);
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes, _) => what.write(at as *mut u8, bytes),
                Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
            }
        }
        if last > 0 {
            FINISHED.fetch_max(last, Ordering::Release);
            presents_landed(last);
        }
        self.log_messages();
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                by_copy,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                ..
            } = &mut *line;
            if !landed.is_empty() {
                let at = std::time::Instant::now();
                kept.extend(landed.into_iter().map(|(lists, order)| (at, lists, order)));
                let waiting: usize = kept.iter().map(|(_, lists, _)| lists.len()).sum();
                LAND_STATS[0].fetch_max(waiting as u64, Ordering::Relaxed);
            }
            in_hand.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            by_copy.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            let mut copy_ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    for (shadow, r) in &flight.back {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.extend(r.iter().copied());
                        copy_ranges.extend(r.iter().map(|&(a, b)| (owner, a, b)));
                    }
                    ranges.extend(flight.backs.iter().copied());
                    copy_ranges.extend(flight.backs.iter().map(|&(a, b)| (0, a, b)));
                    for (owner, a, b) in closed_in_line(&flight.closed) {
                        ranges.push((a, b));
                        copy_ranges.push((owner, a, b));
                    }
                }
            }
            join_ranges(written, ranges);
            join_copy_ranges(by_copy, copy_ranges);
            in_air_changed(written, by_copy);
            *settling = false;
            // What queues hold is looked at by the helper thread (it takes
            // locks a waiter may hold); the landed lists are reset by the
            // lander ([`lander`]), which this landing's notice wakes: not
            // here, where every settle waits for the landing to end.
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        // Only now, with no lock held and the waiters woken: the drops need
        // neither the line's lock nor the submission lock, and no waiter
        // counts on these objects being gone when it wakes (a settle is for
        // title memory, a fence, a value or the count of lists in the air,
        // all set above; the card's budget figures are read, not waited on).
        if last > 0 {
            bury(last);
        }
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` holds the last values signalled on the queues' fences
    /// (the fetch goes to the graphics queue). `seen` holds the pieces
    /// fetched already since the card was last waited for (several
    /// submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut [u64; 2],
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        let _zone = larp_tracy::zone!("card copies back");
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        for (i, r) in plan.ranges.iter().enumerate() {
            for p in 0..r.span.pieces {
                if r.compared && differs[(r.at + p) as usize] == 0 {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched =
                    self.shared_buffer(Pool::ReadBack, size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent(crate::queues::GRAPHICS);
                    let value = self.signal(submitted, crate::queues::GRAPHICS)?;
                    self.fences[crate::queues::GRAPHICS].SetEventOnCompletion(value, self.event)?;
                    let was_working = working(false);
                    wait_card(self.event, "a submission waited for at once");
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // The pieces' guards opened together, copy by copy, before
            // any is put back.
            for chunk in pieces.chunk_by(|a, b| a.0 == b.0) {
                plan.ranges[chunk[0].0].shadow.opening(chunk.iter().map(|&(_, lo, hi, _)| (lo, hi - lo)));
            }
            let mut title = Vec::new();
            for &(i, lo, hi, at) in &pieces {
                // SAFETY: the mapping of the fetched bytes, `total` of
                // them; the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                written[i] += merged;
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        let _ = self.submit(runs, false, false, crate::queues::GRAPHICS, [0; 2]);
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// other queue has run what is signalled on its fence up to `value` (a
    /// value signalled already): a wait on the queue, unless it was told
    /// to wait for that much before. Counted for `why` (a `WHY_` place of
    /// `crate::queues`) if a wait was put on the queue. Taken under the
    /// lock of [`Host::waited`], so that whatever any thread sends to the
    /// queue after it returns is behind the wait.
    fn order(&self, queue: usize, value: u64, why: usize) -> bool {
        let mut waited = self.waited.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a plain query.
        if value <= waited[queue] || unsafe { self.fences[crate::queues::other(queue)].GetCompletedValue() } >= value {
            return false;
        }
        // SAFETY: our queue and the other queue's fence, at a value whose
        // signal is on that queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.fences[crate::queues::other(queue)], value) } {
            fail(format_args!("a host queue could not be told to wait for the other ({e})"));
        }
        waited[queue] = value;
        crate::queues::waited(queue, why);
        crate::cardzones::behind(queue, crate::cardzones::WAIT_OTHER);
        // For the card's clock: the queue stands at this wait once what
        // was sent to it so far has run, until the other reaches `value`.
        if let Some(clock) = self.card_clock() {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let before = state.sent[queue];
            state.waits[queue].push_back((before, value));
            drop(state);
            clock.waits[queue].notify_one();
        }
        true
    }

    /// What host queue `queue`'s clock reads now, the clock its lists'
    /// timestamps are taken from, and its ticks a second.
    pub(crate) fn queue_clock(&self, queue: usize) -> Option<(u64, u64)> {
        let (mut card, mut ours) = (0, 0);
        // SAFETY: plain queries of our queue.
        unsafe {
            self.queues[queue].GetClockCalibration(&mut card, &mut ours).ok()?;
            Some((card, self.queues[queue].GetTimestampFrequency().ok()?))
        }
    }

    /// Signals host queue `queue`'s fence behind what was sent to it: the
    /// value (`submitted` is the submission lock's).
    fn signal(&self, submitted: &mut [u64; 2], queue: usize) -> windows::core::Result<u64> {
        submitted[queue] += 1;
        let value = submitted[queue];
        // SAFETY: our queue and its fence.
        unsafe { self.queues[queue].Signal(&self.fences[queue], value) }?;
        self.signalled[queue].store(value, Ordering::Release);
        Ok(value)
    }

    /// Sends a submission's `lists` to host queue `queue` and signals its
    /// fence behind them: the value. Counted as sent beside the other
    /// queue's work where that queue has work the card may still run that
    /// this one was not told to wait for (diagnostics).
    fn send_lists(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
    ) -> windows::core::Result<u64> {
        self.send_lists_inner(submitted, queue, lists, false)
    }

    fn send_lists_inner(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
        check_device_removed: bool,
    ) -> windows::core::Result<u64> {
        // (None where every list of the submission was left out: then only
        // the signal is sent.)
        if !lists.is_empty() {
            crate::cardzones::sending(self, queue);
            // SAFETY: closed lists and our queue.
            unsafe { self.queues[queue].ExecuteCommandLists(lists) };
            if check_device_removed {
                // `ExecuteCommandLists` returns `void`; fail closed before
                // publishing `signalled` or deferred post-execute readiness
                // notifications (Rule 20).
                // SAFETY: plain device-status query on our live device.
                unsafe { self.device.GetDeviceRemovedReason()? };
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            let other = crate::queues::other(queue);
            let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[queue];
            // SAFETY: a plain query.
            let done = unsafe { self.fences[other].GetCompletedValue() };
            crate::queues::sent(queue, self.signalled[other].load(Ordering::Acquire) > waited.max(done));
        }
        #[cfg(not(feature = "diagnostics"))]
        crate::queues::sent(queue, false);
        self.signal(submitted, queue)
    }

    /// [`Host::send_lists`] in groups: `lists` up to each of `ends` (places
    /// in `lists`, rising, each below its length) go to the queue with the
    /// fence signalled behind them, then the rest as `send_lists` sends
    /// them. The fence values behind the groups that `ends` closes, in
    /// order, and the value behind the last. A group's signal is reached
    /// once the card has run everything sent to the queue up to it: the
    /// mark from which a bottom-of-pipe write at the end of its last list
    /// counts ([`late_met`]).
    fn send_groups(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
        ends: &[usize],
    ) -> windows::core::Result<(Vec<u64>, u64)> {
        let mut marks = Vec::with_capacity(ends.len());
        let mut start = 0;
        for &end in ends {
            crate::cardzones::sending(self, queue);
            // SAFETY: closed lists and our queue.
            unsafe { self.queues[queue].ExecuteCommandLists(&lists[start..end]) };
            marks.push(self.signal(submitted, queue)?);
            crate::queues::marked(queue);
            start = end;
        }
        let last = self.send_lists(submitted, queue, &lists[start..])?;
        Ok((marks, last))
    }

    /// The flights of host queue `of` the card may still be running whose
    /// fence value is above `floor`, oldest first, each with what it
    /// touches (`None`: not known), given to `f` under the line's lock,
    /// with the value of `of`'s fence the other queue was told to wait for
    /// so far ([`Host::order`]). `None` if there are none.
    fn flights<R>(&self, of: usize, floor: u64, f: impl FnOnce(&[(u64, Option<&Touch>)], u64) -> R) -> Option<R> {
        let latest = self.signalled[of].load(Ordering::Acquire);
        let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[crate::queues::other(of)];
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        let floor = floor.max(done);
        if latest <= floor {
            return None;
        }
        let line = line();
        let flights: Vec<(u64, Option<&Touch>)> = line
            .line
            .iter()
            .filter_map(|item| match item {
                Late::Run(flight) if flight.queue == of && flight.fence > floor => Some((flight.fence, flight.touch.as_deref())),
                _ => None,
            })
            .collect();
        if flights.is_empty() {
            return None;
        }
        Some(f(&flights, waited))
    }

    /// Before a send of the layer's to the graphics queue (title bytes,
    /// textures, tile mappings, copies on the card): behind every compute
    /// flight in the air, as what the title's shaders read through views
    /// picked from a heap is not tracked. Counted as a send if `touches`
    /// says a flight names what it writes, else as could not tell, by the
    /// send's `kind` (a `SEND_` place of `crate::queues`). The send is
    /// marked for the compute queue's lists ([`Host::sends_signal`]).
    fn graphics_send(&self, kind: usize, touches: impl Fn(&Touch) -> bool) {
        self.sends_made.store(true, Ordering::Relaxed);
        let decided = self.flights(crate::queues::COMPUTE, 0, |flights, waited| {
            let live: Vec<_> = flights.iter().filter(|f| f.0 > waited).collect();
            let latest = live.last()?.0;
            Some((latest, live.iter().any(|(_, t)| t.is_none_or(&touches))))
        });
        if let Some(Some((latest, named))) = decided {
            let why = if named { crate::queues::WHY_SEND } else { crate::queues::WHY_UNTOLD };
            if self.order(crate::queues::GRAPHICS, latest, why) && !named {
                crate::queues::untold_send(kind);
            }
        }
    }

    /// After a submission's sends to the graphics queue (if it made any):
    /// the graphics queue's fence is signalled behind them, and the value is
    /// what every compute queue submission from here on goes behind
    /// ([`Host::compute_lists`]), whatever ran on the graphics queue after
    /// it.
    fn sends_signal(&self, submitted: &mut [u64; 2], late: bool) {
        if !self.sends_made.swap(false, Ordering::Relaxed) || !late {
            return;
        }
        match self.signal(submitted, crate::queues::GRAPHICS) {
            Ok(value) => self.sends_at.store(value, Ordering::Release),
            Err(e) => fail(format_args!("the sends to the graphics queue could not be followed by a signal ({e})")),
        }
    }

    /// Tile mappings of reserved buffers (`crate::sparse`) go to the
    /// graphics queue ahead of the submission's lists: `send` puts them on
    /// the queue it is given. With `unmaps` (mappings taken out) the queue
    /// goes behind every copy-queue write sent so far and every compute
    /// flight ([`Host::behind_copies`], [`Host::graphics_send`]): a list
    /// that holds nothing of the tiles may still read or write them there.
    /// New mappings need no wait: nothing sent before them reaches their
    /// tiles. Either way the send is marked, so that every compute submission
    /// from here on goes behind it ([`Host::sends_signal`]).
    pub(crate) fn tiles_send(&self, unmaps: bool, send: impl FnOnce(&ID3D12CommandQueue)) {
        Self::send_tile_mappings(
            unmaps,
            || self.behind_copies(crate::queues::GRAPHICS),
            || self.graphics_send(crate::queues::SEND_TILES, |_| false),
            || self.sends_made.store(true, Ordering::Relaxed),
            || crate::submitzones::host(|| send(&self.queues[crate::queues::GRAPHICS])),
        );
    }

    fn send_tile_mappings(
        unmaps: bool,
        wait_for_copies: impl FnOnce(),
        order_graphics_send: impl FnOnce(),
        mark_graphics_send: impl FnOnce(),
        send: impl FnOnce(),
    ) {
        if unmaps {
            wait_for_copies();
            order_graphics_send();
        } else {
            mark_graphics_send();
        }
        send();
    }

    /// A send mapped chunks of the pieces' buffers on the graphics queue
    /// (`crate::sparse::send`, under the submission lock): a fence of
    /// their own is signalled behind them there, for the copy queue
    /// ([`Host::copies_behind_tiles`]). The queues' own fences are left to
    /// the submissions.
    pub(crate) fn geometry_tiles_sent(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed) + 1;
        // SAFETY: our queue and a fence of ours.
        if let Err(e) = unsafe { self.queues[crate::queues::GRAPHICS].Signal(&self.tiles_fence, value) } {
            fail(format_args!("the tile mappings' fence could not be signalled on the graphics queue ({e})"));
        }
        self.tiles_sent.store(value, Ordering::Relaxed);
    }

    /// The copy queue runs nothing sent to it from here on before the
    /// graphics queue has mapped every chunk of the pieces' buffers whose
    /// mapping was sent to it so far: a wait on the copy queue for the mappings' fence,
    /// unless it waits for that much already or the fence has reached it.
    /// Under the submission lock, as the sends are. No queue waits for
    /// what is sent after its own wait: the fence's signal is on the
    /// graphics queue before this wait is on the copy queue, and a host
    /// queue's wait for the copy queue ([`Host::behind_copies`]) is for a
    /// signal the copy queue got before or gets behind this.
    fn copies_behind_tiles(&self) {
        drain_copy_worker();
        let value = self.tiles_sent.load(Ordering::Relaxed);
        if value <= self.tiles_waited.load(Ordering::Relaxed) {
            return;
        }
        self.tiles_waited.store(value, Ordering::Relaxed);
        // SAFETY: a plain query.
        if unsafe { self.tiles_fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and a fence of ours, at a value whose signal is
        // on the graphics queue.
        if let Err(e) = unsafe { self.copy_queue.Wait(&self.tiles_fence, value) } {
            fail(format_args!("the copy queue could not be told to wait for the tile mappings ({e})"));
        }
        crate::pieces::copies_waited();
    }

    /// The title's waits put a submission to host queue `queue` behind the
    /// flights `after` names (per host queue, [`Host::execute_late`]): the
    /// other queue's fence value its work is behind by the title's waits,
    /// this one's or an earlier one's on the same queue. What is above it
    /// on the other queue the title left unordered against this submission.
    fn title_ordered(&self, queue: usize, after: [u64; 2]) -> u64 {
        let other = after[crate::queues::other(queue)];
        self.ordered[queue].fetch_max(other, Ordering::AcqRel).max(other)
    }

    /// Before a graphics queue submission's lists (what they touch `g`) go
    /// to the card: behind each compute flight in the air they share
    /// something with ([`meet`]), behind every compute flight if the
    /// layer takes a texture a flight may read through a view picked from
    /// a heap to a copy layout ([`untold`]), and behind a compute flight
    /// whose copy back takes a texture to a copy layout that the lists may
    /// reach so ([`bracketed`]). `floor` is the compute queue's fence value
    /// the title's waits put them behind ([`Host::title_ordered`]).
    fn graphics_lists(&self, g: &Touch, floor: u64) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let Some((shared, untold)) =
            self.flights(COMPUTE, floor, |flights, waited| across(GRAPHICS, g, flights, waited, floor))
        else {
            return;
        };
        self.order(GRAPHICS, shared, crate::queues::WHY_SHARED);
        if let Some((latest, found)) = untold {
            let waited = self.order(GRAPHICS, latest, crate::queues::WHY_UNTOLD);
            crate::queues::untold_textures(GRAPHICS, found, waited);
        }
    }

    /// Before a compute queue submission's lists (what they touch `c`) go
    /// to the card: behind what they need of the graphics queue, and no
    /// more. One wait, for the furthest of
    /// - `title`, the graphics queue's fence value behind the list that
    ///   ends at the bottom-of-pipe write that met the title's value waits
    ///   before them (the flight's own if the write did not end its list);
    /// - with `setup` (a title list with a wait for earlier work), all sent
    ///   to the graphics queue so far;
    /// - the layer's last sends ([`Host::sends_signal`]): its own, or an
    ///   earlier submission's;
    /// - each graphics flight in the air they share something with
    ///   ([`meet`]), every one if the layer takes a texture a flight may
    ///   read through a view picked from a heap to a copy layout
    ///   ([`untold`]), and one whose copy back takes a texture to a copy
    ///   layout that the lists may reach so ([`bracketed`]);
    ///
    /// counted for the reason that asked the furthest (the title's first on
    /// a tie, then a setup list's, the sends', what both touch). `floor` is
    /// the graphics queue's fence value the title's waits put them behind
    /// ([`Host::title_ordered`]).
    fn compute_lists(&self, c: &Touch, title: u64, floor: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = (title, crate::queues::WHY_TITLE);
        let mut raise = |value: u64, why: usize| {
            if value > need.0 {
                need = (value, why);
            }
        };
        if setup {
            raise(self.signalled[GRAPHICS].load(Ordering::Acquire), crate::queues::WHY_SETUP);
        }
        raise(self.sends_at.load(Ordering::Acquire), crate::queues::WHY_SEND);
        let mut found = [0; 2];
        if let Some((shared, untold)) = self.flights(GRAPHICS, floor, |flights, waited| across(COMPUTE, c, flights, waited, floor)) {
            raise(shared, crate::queues::WHY_SHARED);
            if let Some((latest, textures)) = untold {
                raise(latest, crate::queues::WHY_UNTOLD);
                found = textures;
            }
        }
        let (value, why) = need;
        let waited = self.order(COMPUTE, value, why) && why == crate::queues::WHY_UNTOLD;
        if found != [0; 2] {
            crate::queues::untold_textures(COMPUTE, found, waited);
        }
    }

    /// A compute queue submission's lists go behind the relay's last fetch
    /// of card copies' pieces on the graphics queue ([`RELAY_FETCH`]), if
    /// the card has not run it: a wait on the relay's own fence. Called
    /// with [`QUEUE_ORDER`] held up to the lists' `ExecuteCommandLists`, so
    /// that a fetch is either behind them (it waits for every compute flight
    /// sent before it) or ahead of them. (Not in the card's clock's waits:
    /// the compute queue counts as running while it stands there.)
    fn behind_fetch(&self) {
        let mark = {
            let mut mark = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
            match mark.as_mut() {
                Some(m) if m.told < m.value => {
                    m.told = m.value;
                    Some((m.fence.clone(), m.value))
                }
                _ => None,
            }
        };
        let Some((fence, value)) = mark else { return };
        // SAFETY: a plain query.
        if unsafe { fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and the relay's fence, at a value whose signal
        // is on the graphics queue.
        if let Err(e) = unsafe { self.queues[crate::queues::COMPUTE].Wait(&fence, value) } {
            fail(format_args!("the compute queue could not be told to wait for the relay's fetch ({e})"));
        }
        crate::queues::waited(crate::queues::COMPUTE, crate::queues::WHY_FETCH);
        crate::cardzones::behind(crate::queues::COMPUTE, crate::cardzones::WAIT_FETCH);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` on host queue `queue`
    /// (`crate::queues`), behind the flights whose fence values `after`
    /// names per host queue (the title's value waits before them met by
    /// those flights' bottom-of-pipe writes), and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, queue: usize, after: [u64; 2]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        // The profiler's zones of what is done here around the submission.
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Join);
        late_threads();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, true, false, queue, after)
        };
        let Some((submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let most = {
            let mut line = line();
            let Line { line: items, written, by_copy, lists: flying, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.backs.iter().copied())
                    .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
            );
            join_copy_ranges(
                by_copy,
                sent.back
                    .iter()
                    .flat_map(|(shadow, ranges)| {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.iter().map(move |&(a, b)| (owner, a, b))
                    })
                    .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                    .chain(closed_in_line(&sent.closed)),
            );
            in_air_changed(written, by_copy);
            *flying += order.len();
            items.push(Late::Run(Flight {
                number: sent.number,
                queue: sent.queue,
                fence: sent.fence,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                closed: sent.closed,
                backs: sent.backs,
                touch: sent.touch,
                layers: sent.layers,
                sent_at: sent.sent_at,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)));
            *flying >= LATE_MOST
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        crate::submitzones::to(crate::submitzones::Place::Most);
        if most {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < LATE_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        // (The lists of landed flights are reset by the lander, which each
        // landing wakes: not here, on the thread the frame waits for, nor
        // on the relay, whose landings every settle waits for.)
        drop(submitted);
    }

    /// Runs `list`, a closed list of frame generation's
    /// (`crate::dlssfg`), on the graphics queue, behind everything sent to
    /// it so far, and signals `fence` with `value` behind it. The list
    /// reads the texture the title presents and textures of the caller's
    /// own, and writes those and the swap chain's buffer: nothing a flight
    /// lands, so it is no flight and nothing settles for it.
    pub(crate) fn run_own(&self, list: &ID3D12GraphicsCommandList, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
        // SAFETY: a closed list, our queue and the caller's fence.
        unsafe {
            self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
            self.queues[crate::queues::GRAPHICS].Signal(fence, value)?;
        }
        self.card_sent(crate::queues::GRAPHICS);
        Ok(())
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], true, true, crate::queues::GRAPHICS, [0; 2]) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, by_copy, lists: flying, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.backs.iter().copied())
                    .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
            );
            join_copy_ranges(
                by_copy,
                sent.back
                    .iter()
                    .flat_map(|(shadow, ranges)| {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.iter().map(move |&(a, b)| (owner, a, b))
                    })
                    .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                    .chain(closed_in_line(&sent.closed)),
            );
            in_air_changed(written, by_copy);
            *flying += 1;
            items.push(Late::Run(Flight {
                number,
                queue: sent.queue,
                fence: sent.fence,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                closed: sent.closed,
                backs: sent.backs,
                touch: sent.touch,
                layers: sent.layers,
                sent_at: sent.sent_at,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Waits until the thread that lands flights ([`relay_worker`]) has
    /// landed everything in the air ([`late`]) and nothing is being landed.
    /// Every point that settled the flights comes here, so each still sees
    /// title memory, fences and bottom-of-pipe values as after a settle.
    /// `submitted` is the submission lock's value (held by the caller; the
    /// landing thread never takes it); `why` one of the `WHY_` places.
    /// Nothing happens if nothing flies.
    fn settle(&self, _submitted: &mut [u64; 2], why: usize) {
        if !late() {
            return;
        }
        let _zone = larp_tracy::zone!("settle: every flight landed", "why {why}");
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
        relay_wait(why, |line| line.line.is_empty() && !line.settling);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent to host
    /// queue `queue` (the graphics queue without `late`), behind the flights
    /// `after` names, and what is to be done once they have run comes back
    /// with the submission lock still held.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        late: bool,
        own: bool,
        queue: usize,
        after: [u64; 2],
    ) -> Option<(std::sync::MutexGuard<'a, [u64; 2]>, Sent)> {
        let queue = if late { queue } else { crate::queues::GRAPHICS };
        // Diagnostics, with the fed heap's check: the lists' host queue,
        // for its lines (`crate::heapfeed::Reads::check`).
        #[cfg(feature = "diagnostics")]
        let _fed = crate::heapfeed::Submitting::to(queue);
        // The profiler's zones of the stages from here to the return.
        let _zones = crate::submitzones::submission();
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // Diagnostics: the phases of the submission (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Begin);
        let hitch_on = present::hitch_collecting();
        let pre_batch = crate::perf_flags::opt_pre_batch();
        let mut pre = pre_batch.then(PreSubmitBatch::default);
        let t_heap = hitch_on.then(std::time::Instant::now);
        // Resolve any deferred heap-pass tickets before taking `self.submitted`
        // so waiting on an in-flight heap pass never stalls other submissions.
        resolve_pending_heap_spans(runs);
        if let Some(t) = t_heap {
            present::hitch_add(present::HITCH_HEAP_WAIT, t.elapsed().as_micros() as u64);
        }
        let t_lock = hitch_on.then(std::time::Instant::now);
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = t_lock {
            present::hitch_add(present::HITCH_SUBMIT_LOCK, t.elapsed().as_micros() as u64);
        }
        #[cfg(feature = "diagnostics")]
        let locked = std::time::Instant::now();
        crate::submitzones::to(crate::submitzones::Place::Plan);
        let was_working = working(true);
        submitting(1, runs.len());
        // Materialize deferred heap-span refreshes & open-object uses once per
        // unique `(heap_id, frame, snapshot)` before `plan_card_order`,
        // `late_blocked`, `AskOnce`, and `take_open_uses` inspect `runs`.
        materialize_heap_spans(runs);
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        if late {
            plan_card_order(runs);
        } else {
            PLANNED.with(|p| p.borrow_mut().clear());
        }
        crate::submitzones::to(crate::submitzones::Place::Blocked);
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if let Some(why) = late_blocked(runs) {
            if why == WHY_READ {
                #[cfg(feature = "diagnostics")]
                let read_settle = ReadSettle::begin(runs);
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| blocked_by(&line.written, &line.by_copy, runs, false).is_none());
                #[cfg(feature = "diagnostics")]
                read_settle.end();
            } else {
                self.settle(&mut submitted, why);
            }
        }
        crate::submitzones::to(crate::submitzones::Place::Sweep);
        tick();
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            let t_sweep = hitch_on.then(std::time::Instant::now);
            sweep();
            if let Some(t) = t_sweep {
                present::hitch_add(present::HITCH_SWEEP, t.elapsed().as_micros() as u64);
            }
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if now_ms() > SWEPT.load(Ordering::Relaxed) + SWEEP_SETTLE_MS {
            // Run sweep without draining the GPU pipeline: stage::sweep and
            // shadow::let_go_idle guard in-flight resources via IDLE_FRAMES,
            // refcounts, and deferred retirement (`retire_release`).
            let t_sweep = hitch_on.then(std::time::Instant::now);
            sweep();
            if let Some(t) = t_sweep {
                present::hitch_add(present::HITCH_SWEEP, t.elapsed().as_micros() as u64);
            }
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        crate::submitzones::to(crate::submitzones::Place::Begin);
        let behind = late && flying();
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        // The title's freed view slots whose lists have finished go back to its pool.
        crate::slotfree::send();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The graphics queue's work of this submission (its sends, and its
        // lists if they run there) goes behind a compute flight the title's
        // value waits before it wait for. Otherwise it waits for compute
        // flights only where a send or the lists touch what they touch
        // ([`Host::graphics_send`], [`Host::graphics_lists`]). Compute
        // lists go behind the graphics queue's work they need, and no more
        // ([`Host::compute_lists`]).
        if queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, after[crate::queues::COMPUTE], crate::queues::WHY_TITLE);
        }
        let floor = self.title_ordered(queue, after);
        crate::queues::submitted(queue);
        // A title list with a wait for earlier work (its setup lists): the
        // submission goes behind everything submitted before it on both
        // host queues (on the compute queue at [`Host::compute_lists`]); on
        // its own queue the wait is the list's, recorded anew where the
        // list was submitted before with no reset ([`Host::sync_list`]).
        let setup = runs.iter().any(|r| r.repeat().syncs);
        for r in runs {
            let repeat = r.repeat();
            if repeat.again {
                crate::queues::repeated(queue, repeat.syncs, repeat.worked);
            }
        }
        if setup && queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, submitted[crate::queues::COMPUTE], crate::queues::WHY_SETUP);
        }
        // Uploads into title texture objects at the title's events
        // (`crate::texevents`, the video planes): on the queue ahead of
        // every list of this submission.
        self.object_send(this_submission, pre.as_mut());
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let (lock, before) = ((locked - called).as_micros() as u64, (started - locked).as_micros() as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        // Reuse the submitting thread's `Batch` capacity across submissions.
        thread_local! {
            static BATCH_POOL: std::cell::RefCell<Batch> = std::cell::RefCell::new(Batch::default());
        }
        let mut batch = BATCH_POOL.with(|b| std::mem::take(&mut *b.borrow_mut()));
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (one run showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        crate::submitzones::to(crate::submitzones::Place::AskOnce);
        crate::vmcalls::set(crate::vmcalls::Phase::AskOnce);
        // One write-watch asking for everything the submission refreshes
        // (`crate::watch::ask_once`): per copy, the span of its refreshed
        // ranges.
        {
            thread_local! {
                static ASK_SCRATCH: std::cell::RefCell<(FastMap<usize, (usize, usize)>, Vec<(usize, usize)>)> =
                    std::cell::RefCell::new((FastMap::default(), Vec::new()));
            }
            ASK_SCRATCH.with(|cell| {
                let (spans, ranges) = &mut *cell.borrow_mut();
                spans.reuse();
                ranges.reuse();
                for list in runs {
                    for step in &list.deferred().copies {
                        if let Step::Refresh(shadow, address, len, _) = step
                            && !shadow.unwatched()
                        {
                            let span = spans
                                .entry(std::sync::Arc::as_ptr(shadow) as usize)
                                .or_insert((*address, *address + *len));
                            *span = (span.0.min(*address), span.1.max(*address + *len));
                        }
                    }
                }
                // The sources of steps done on the card ([`copy_late`],
                // [`refresh_late`]): whether the title wrote them under the
                // flights' writes is told by this asking.
                let mut add_span = |shadow: &std::sync::Arc<crate::shadow::Shadow>, a: usize, b: usize| {
                    if shadow.unwatched() {
                        return;
                    }
                    let span = spans.entry(std::sync::Arc::as_ptr(shadow) as usize).or_insert((a, b));
                    *span = (span.0.min(a), span.1.max(b));
                };
                PLANNED.with(|p| {
                    for planned in p.borrow().values() {
                        match planned {
                            Planned::Copy(source, _, src, len, _) => add_span(source, *src, *src + *len),
                            Planned::Refresh(pieces) => {
                                for (w, a, b) in pieces {
                                    add_span(w, *a, *b);
                                }
                            }
                            Planned::Fill(shadow, _, _, _, _, from, to) => add_span(shadow, *from, *to),
                            Planned::Wait(..) => {}
                        }
                    }
                });
                ranges.extend(spans.values().copied());
                crate::watch::ask_once(ranges);
                // Steps planned for the card whose source the title wrote under
                // the flights' writes: off the plan, and if that blocks the
                // submission now, the wait it would have had before its steps
                // (only for the flights that write what it reads), and the
                // asking again (the landing wrote title memory).
                if late && recheck_plan() && late_blocked(runs) == Some(WHY_READ) {
                    let settling = std::time::Instant::now();
                    {
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                        relay_wait(WHY_READ, |line| blocked_by(&line.written, &line.by_copy, runs, false).is_none());
                    }
                    let waited = settling.elapsed();
                    CARD_ORDER[7].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                    settled += waited;
                    crate::watch::ask_once(ranges);
                }
                // Behind flights: the title wrote memory that a flight's shaders
                // may write too, and this submission refreshes it. The flights
                // are settled, and the asking made again: the copy-back wrote
                // title memory, which other copies of it must see.
                if behind && stale_under_flights(runs) {
                    let settling = std::time::Instant::now();
                    self.settle(&mut submitted, WHY_STALE);
                    settled += settling.elapsed();
                    crate::watch::ask_once(ranges);
                }
            });
        }
        crate::vmcalls::set(crate::vmcalls::Phase::Refresh);
        let mut noted = PreludeNotes::default();
        // Where groups of `lists` end ([`Host::send_groups`]), and per run
        // the group its list is in.
        let mut ends: Vec<usize> = Vec::new();
        let mut groups_of: Vec<usize> = Vec::with_capacity(runs.len());
        let any_waits = PLANNED.with(|p| p.borrow().values().any(|v| matches!(v, Planned::Wait(..))));
        for (i, list) in runs.iter().enumerate() {
            crate::submitzones::to(crate::submitzones::Place::Steps);
            // Fills of this list to be done on the CPU once the flights
            // that write their bytes have landed ([`fill_late`]): waited
            // for here, with no list's steps under way.
            if any_waits {
                let waits: Vec<(usize, usize)> = PLANNED.with(|p| {
                    p.borrow().values().filter_map(|v| match v {
                        &Planned::Wait(l, a, b) if l == i => Some((a, b)),
                        _ => None,
                    }).collect()
                });
                if !waits.is_empty() {
                    let met = |line: &Line| waits.iter().any(|&(a, b)| touches(&line.written, a, b));
                    if met(&line()) {
                        let waiting = std::time::Instant::now();
                        {
                            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                            relay_wait(WHY_READ, |line| !met(line));
                        }
                        let waited = waiting.elapsed();
                        FILL_LATE[1].fetch_add(1, Ordering::Relaxed);
                        FILL_LATE[2].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                        settled += waited;
                    }
                }
            }
            list.run_deferred(&mut batch);
            crate::submitzones::to(crate::submitzones::Place::Preludes);
            firsts.push(lists.len());
            let repeat = list.repeat();
            if repeat.again
                && repeat.syncs
                && let Some(sync) = self.sync_list(this_submission)
            {
                lists.push(Some(sync));
            }
            if let Some(prelude) = list.prelude(&mut noted) {
                lists.push(Some(prelude));
            }
            crate::cardzones::layers_before(i, queue);
            // A list given back with nothing recorded since (that of a
            // title list submitted again with no reset) is not run: its
            // allocator may have been reset since.
            if list.released() {
                crate::allocators::skipped();
            } else {
                #[cfg(feature = "diagnostics")]
                if list.untouched() {
                    crate::allocators::sent_untouched();
                }
                // Its title barriers run, in this order: the layouts they
                // leave are the textures' from here.
                list.layouts_submitted();
                lists.push(list.list.cast().ok());
                // Frame generation's colour without the interface: a copy this list recorded
                // before the title's interface composite is the frame's (`crate::hudless`).
                crate::hudless::submitted(list.take_hudless());
            }
            // A list that ends at a bottom-of-pipe value write a queue may
            // wait for ends a group: the fence is signalled behind it, and
            // the write counts from there, not from the end of the flight.
            groups_of.push(ends.len());
            if late && list.ends_at_write() {
                ends.push(lists.len());
            }
        }
        // Copies of the textures the title reads by raw address
        // (`crate::copyback`), behind the lists that wrote them; every
        // host texture's layouts are as the lists leave them.
        if !own {
            if let Some(behind) = crate::copyback::behind(self, runs, this_submission, &mut noted.moves) {
                lists.push(Some(behind));
            }
        }
        crate::submitzones::to(crate::submitzones::Place::Flush);
        batch.flush();
        batch.refreshes.reuse();
        batch.index.reuse();
        BATCH_POOL.with(|b| *b.borrow_mut() = batch);
        crate::submitzones::to(crate::submitzones::Place::Snapshots);
        crate::watch::ask_once_end();
        crate::vmcalls::set(crate::vmcalls::Phase::Snapshot);
        // The snapshots of the ranges shaders may write, left for now
        // (`crate::shadow::take_snapshots`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        crate::vmcalls::set(crate::vmcalls::Phase::CardBefore);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late;
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // Snapshot `opt_copy_batch` once under the submission lock so a live
        // F10 toggle cannot skip both `pieces_send` and `small_and_heap_send`.
        let copy_batch = crate::perf_flags::opt_copy_batch();
        // The pieces' uploads (`crate::pieces`): ahead of everything of
        // this submission (merged into `small_and_heap_send` when copy batching is ON).
        if !copy_batch {
            crate::submitzones::to(crate::submitzones::Place::PiecesSend);
            self.pieces_send(this_submission);
        }
        // Textures of the title's events (`crate::texevents`): their copies
        // ahead of this submission's lists, then the slots the events wrote.
        crate::submitzones::to(crate::submitzones::Place::TextureSend);
        let t_tex = hitch_on.then(std::time::Instant::now);
        self.texture_send(this_submission, pre.as_mut());
        if let Some(t) = t_tex {
            present::hitch_add(present::HITCH_TEX_SEND, t.elapsed().as_micros() as u64);
        }
        // Buffer objects (`crate::bufobj`, diagnostics): the lists that used
        // one while a write lock on it was open, against the lock now; and
        // the check's sweep, once a frame.
        // An object a list used under an open write lock: the title wrote
        // the bytes the list reads before it recorded the use, and the
        // close that would send them up has not come or comes later. Its
        // bytes as they are now go up ahead of this submission, as the
        // console's GPU reads them when the list runs.
        // Each object goes up once a submission however many of its lists used it: every
        // upload lands ahead of all of them and reads the same title memory.
        {
            let _zone = larp_tracy::zone!("submit: open_uses");
            struct ClearScratch;
            impl Drop for ClearScratch {
                fn drop(&mut self) {
                    OPEN_USES_LIST.with_borrow_mut(|v| v.clear());
                    OPEN_USES_UNIQUE.with_borrow_mut(|v| v.clear());
                }
            }
            let _clear = ClearScratch;
            SENT_OBJECTS.with_borrow_mut(|sent| sent.clear());
            OPEN_USES_UNIQUE.with_borrow_mut(|unique| {
                unique.clear();
                OPEN_USES_LIST.with_borrow_mut(|used| {
                    for l in runs.iter() {
                        // Diagnostics: the list's uses of textures against the title's
                        // barriers, in the order of submission.
                        #[cfg(feature = "diagnostics")]
                        crate::barriers::submitted(l);
                        used.clear();
                        l.drain_open_uses_into(used);
                        if used.is_empty() {
                            continue;
                        }
                        SENT_OBJECTS.with_borrow_mut(|sent| {
                            for object in used.iter().filter(|o| o.in_class()) {
                                if sent.first(object) {
                                    crate::bufobj::lock_event(object);
                                    unique.push(object.clone());
                                }
                            }
                        });
                        #[cfg(feature = "diagnostics")]
                        crate::bufobj::submitting(used.as_slice());
                    }
                    used.clear();
                });
                crate::shadow::objects_written_batch(unique, |bytes| {
                    crate::bufobj::sent_at_submission(bytes);
                });
                unique.clear();
            });
        }
        #[cfg(feature = "diagnostics")]
        crate::bufobj::check::sweep();
        // Taken buffers' and buffer objects' bytes
        // (`crate::shadow::owned_sends`): up ahead of everything.
        crate::submitzones::to(crate::submitzones::Place::SmallSend);
        if copy_batch {
            self.small_and_heap_send(this_submission, pre.as_mut());
        } else {
            if crate::shadow::owned_sends_waiting() {
                self.small_send(this_submission, pre.as_mut());
            }
            // The fed heap's copies (`crate::heapfeed`), whichever threads
            // queued them: to the copy queue, and this submission's lists behind
            // them where they are sent ([`Host::behind_copies`]).
            if crate::heapfeed::queued() {
                crate::heapfeed::send(self, this_submission);
            }
        }
        let heapfeed_incomplete = crate::heapfeed::take_incomplete();
        let can_fold_pre = late
            && queue == crate::queues::GRAPHICS
            && ends.is_empty()
            && !heapfeed_incomplete
            && pre.as_ref().is_some_and(PreSubmitBatch::can_fold);
        if !can_fold_pre {
            if let Some(batch) = pre.take() {
                batch.flush(self, this_submission, hitch_on);
            }
        }
        if heapfeed_incomplete {
            // Staging allocation failed partway and left unflushed writes in
            // `pending_small`: settle in-flight submissions to reclaim upload
            // arenas and retry once before this submission executes.
            self.settle(&mut submitted, 0);
            crate::heapfeed::send(self, this_submission);
            // Clear any residual flag if the retry also hit OOM so the next
            // submission's successful drain never triggers a spurious settle.
            let _ = crate::heapfeed::take_incomplete();
        }
        // Tile mappings of reserved buffers (`crate::sparse`): the memory of
        // what the lists of this submission and later ones use, on the
        // graphics queue ahead of them. If `sparse::send` actually emits tile
        // ops, flush any deferred `PreSubmitBatch` first (outside the sparse
        // lock) to preserve exact baseline queue order.
        crate::sparse::send_with_before(self, || {
            if let Some(batch) = pre.take() {
                batch.flush(self, this_submission, hitch_on);
            }
        });
        crate::submitzones::to(crate::submitzones::Place::CardBefore);
        let card = self.card_before(runs, flown, this_submission, pre_batch, &mut pre, hitch_on);
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        let folded_pre = pre.take().and_then(|batch| batch.close_for_fold(hitch_on));
        let folded_sends_made = if let Some(folded) = folded_pre.as_ref() {
            prepend_folded_list(&mut lists, &mut ends, folded.cmd.clone());
            self.sends_made.swap(false, Ordering::Relaxed)
        } else {
            self.sends_signal(&mut submitted, late);
            false
        };
        let prepared = std::time::Instant::now();
        // What the lists touch, kept with the flight for the other queue's
        // work while they may run; the lists behind the other queue's
        // flights they need. (Every signal of a host queue is made under the
        // submission lock: the next on `queue` is this submission's first.)
        let touch = late.then(|| Box::new(Touch::of(runs, card.as_ref(), &noted, submitted[queue])));
        if let Some(t) = &touch {
            if queue == crate::queues::GRAPHICS {
                self.graphics_lists(t, floor);
            } else {
                self.compute_lists(t, after[crate::queues::GRAPHICS], floor, setup);
            }
        }
        if late {
            crate::submitzones::to(crate::submitzones::Place::Execute);
            let signalled = crate::submitzones::host(|| -> windows::core::Result<(Vec<u64>, u64)> {
                // The compute queue's lists and the relay's fetch go to the
                // queues one at a time ([`Host::behind_fetch`]).
                let _order = (queue == crate::queues::COMPUTE).then(|| {
                    let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    self.behind_fetch();
                    order
                });
                // A group that would end with the submission's last list
                // is the submission itself.
                ends.retain(|&end| end < lists.len());
                // Behind every copy the copy queue was sent so far, whichever
                // thread queued it: the lists may read what any of them
                // copies.
                self.behind_copies(queue);
                if folded_pre.is_some() {
                    // Folded path requires `ends.is_empty()` so there is a
                    // single `ExecuteCommandLists`; `send_lists_inner(..., true)`
                    // checks `GetDeviceRemovedReason()` BEFORE `signal()`
                    // publishes `signalled` (Rule 20) while preserving exact
                    // `queues::sent` accounting.
                    debug_assert!(ends.is_empty());
                    let fence = self.send_lists_inner(&mut submitted, queue, &lists, true)?;
                    Ok((Vec::new(), fence))
                } else {
                    self.send_groups(&mut submitted, queue, &lists, &ends)
                }
            });
            crate::submitzones::to(crate::submitzones::Place::After);
            let (marks, fence) = match signalled {
                Ok(sent) => {
                    self.card_sent(queue);
                    sent
                }
                Err(e) => {
                    if let Some(folded) = folded_pre {
                        folded.leak_on_device_loss();
                    }
                    fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                }
            };
            if let Some(folded) = folded_pre {
                if folded_sends_made {
                    self.sends_at.store(fence, Ordering::Release);
                }
                folded.complete(this_submission, hitch_on);
            }
            let back = declared_writes(runs);
            let closed = closed_ranges(runs);
            let backs: Vec<(usize, usize)> = runs
                .iter()
                .flat_map(|l| {
                    l.deferred()
                        .backs
                        .iter()
                        .filter(|&&(_, _, [row, rows, _])| row > 0 && rows > 0)
                        .map(|&(_, at, [row, rows, pitch])| {
                            let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                            (at, at.saturating_add(span))
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            // Each write counts from the signal behind its list's group.
            let writes = runs
                .iter()
                .zip(&groups_of)
                .flat_map(|(l, &group)| {
                    let mark = marks.get(group).copied().unwrap_or(fence);
                    l.deferred().writes.iter().map(|&(at, what, bytes)| (at, what, bytes, mark)).collect::<Vec<_>>()
                })
                .collect();
            let prep_us = (prepared - started).saturating_sub(settled).as_micros() as u64;
            SUBMISSION_US[0].fetch_add(prep_us, Ordering::Relaxed);
            present::hitch_add(present::HITCH_PREP, prep_us);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock, before);
            let sent = Sent {
                number: this_submission,
                queue,
                fence,
                card,
                back,
                closed,
                backs,
                writes,
                touch,
                layers: crate::cardzones::layers_sent(runs.len(), queue),
                sent_at: crate::cardzones::sent_at(),
            };
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`LARP_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        crate::submitzones::to(crate::submitzones::Place::Sync);
        submitting(2, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Card);
        // Behind every copy the copy queue was sent so far, as above.
        self.behind_copies(crate::queues::GRAPHICS);
        for (i, group) in groups.iter().enumerate() {
            let _zone = larp_tracy::zone!("synchronous submission: run and wait");
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                let waited = self.send_lists(&mut submitted, crate::queues::GRAPHICS, group).and_then(|value| {
                    self.card_sent(crate::queues::GRAPHICS);
                    self.fences[crate::queues::GRAPHICS].SetEventOnCompletion(value, self.event)
                });
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _waiting = crate::submitzones::within(crate::submitzones::Kind::Landings);
                        // A submission the card has not finished in 5 s is
                        // named with what it holds, then waited for as
                        // before: a title that waits on it gives up
                        // (the title's watchdog after about 30 s)
                        // and nothing said which lists were on the card.
                        #[cfg(feature = "diagnostics")]
                        if WaitForSingleObject(self.event, 5000) == windows::Win32::Foundation::WAIT_TIMEOUT {
                            let held = if timing() { &runs[i..=i] } else { &runs[..] };
                            tracing::warn!(lists = held.len(), submission = this_submission, "host submission: not finished after 5 s; its lists follow");
                            for (n, run) in held.iter().enumerate() {
                                let pipelines = run.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone();
                                let notes = run.notes.lock().unwrap_or_else(|e| e.into_inner());
                                tracing::warn!("  unfinished list {n}: {} commands, pipelines {pipelines:?}", notes.len());
                                // (all of them: the one the card stopped in may be the
                                // list's first, as vkd3d-proton's breadcrumbs showed)
                                for note in notes.iter().take(400) {
                                    tracing::warn!("  unfinished list {n} command: {}", note.0.chars().take(6000).collect::<String>());
                                }
                            }
                            wait_long(self.event, "a host submission");
                            tracing::warn!(ms = started.elapsed().as_millis(), submission = this_submission, "host submission: finished after all");
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        {
                            let _waiting = crate::submitzones::within(crate::submitzones::Kind::Landings);
                            WaitForSingleObject(self.event, INFINITE);
                        }
                        stood(started);
                        working(true);
                    }
                    // Not sent, or sent and not waited for: what follows
                    // counts this submission finished, and what it retired
                    // is freed on that count, under lists that may run.
                    Err(e) => fail(format_args!("a synchronous submission could not be sent and waited for ({e})")),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }.unwrap_or(1);
                let mut timed = 0.0;
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    timed += ms;
                    crate::copystat::command_took(&op, ms);
                }
                // What the wait took past the timed commands.
                use crate::copystat::C;
                let outside = (started.elapsed().as_secs_f64() * 1e3 - timed).max(0.0);
                crate::copystat::add(C::TimedGroups, 1);
                crate::copystat::add(if i == 0 { C::TimedOutsideFirstUs } else { C::TimedOutsideUs }, (outside * 1e3) as u64);
                let notes = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                crate::copystat::add(C::UntimedCommands, notes.saturating_sub(STAMPS as usize - 1) as u64);
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::debug!(ms = started.elapsed().as_millis(), commands, "host lists: a slow one (timing run)");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::debug!("  slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        crate::cardzones::layers_unread();
        FINISHED.fetch_max(this_submission, Ordering::Release);
        let gpu = prepared.elapsed();
        let prep_us = (prepared - started).as_micros() as u64;
        let gpu_us = gpu.as_micros() as u64;
        SUBMISSION_US[0].fetch_add(prep_us, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu_us, Ordering::Relaxed);
        present::hitch_add(present::HITCH_PREP, prep_us);
        present::hitch_add(present::HITCH_GPU_WAIT, gpu_us);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "host submission: slow, over 250 ms");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            // Flights sent ahead were settled before this submission was
            // sent: the card stood in one of these lists.
            for (n, run) in runs.iter().enumerate() {
                let pipelines = run.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone();
                tracing::error!("the submission at the removal, list {n} of {}: pipelines {pipelines:?}", runs.len());
            }
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Back);
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = declared_writes(runs);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock, before);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if crate::host::late() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        // What waited for this submission goes once the submission lock is
        // let go (the drops need no lock of ours, and no other submission
        // need wait for them), and still before the caller hears that the
        // submission is done.
        drop(submitted);
        bury(this_submission);
        working(was_working);
        None
    }

    /// With `LARP_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (the whole
    /// command in a diagnostics build, the program in one without; or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            // vkd3d-proton has only the settings, as stubs: no data.
            return if dred_on() { "; no device-removed data from this D3D12".to_owned() } else { String::new() };
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                // Without the settings the runtime answers DXGI_ERROR_UNSUPPORTED
                // (0x887A0004), which reads like the removal's reason: it is not.
                Err(_) if !dred_on() => {
                    text.push_str(
                        "; no breadcrumbs: device-removed data is off (LARP_D3D12_DRED=1 records the command \
                         each list stopped at and the faulting address)",
                    );
                    return text;
                }
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            // No list in flight and no faulting address: the GPU was not
            // stopped in a command of ours. The removal came from outside the
            // lists (the driver itself, e.g. NVIDIA's shader heap filled, or
            // a reset), which a switch on what the lists do will not change.
            if progress.is_empty() && fault_va.is_none() {
                text.push_str(
                    "; no list was in flight and no page fault: the device was removed outside our command \
                     lists (on NVIDIA check the shader heap: larp.exe nv-profile)",
                );
            }
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // The k-th marker command is the k-th note.
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12 debug layer: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// This thread's own view heaps ([`TargetViews`]): the start of each,
    /// render target and depth.
    fn target_views(&self) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE) {
        TARGET_VIEWS.with(|views| {
            let views = views.get_or_init(|| {
                let heap = |kind, count| {
                    // SAFETY: a plain creation on our device.
                    unsafe {
                        self.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: kind,
                            NumDescriptors: count,
                            ..Default::default()
                        })
                    }
                    .unwrap_or_else(|e| fail(format_args!("no heap for a thread's target views ({e})")))
                };
                TargetViews {
                    rtvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGET_SLOTS),
                    dsvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
                }
            });
            // SAFETY: plain queries of live heaps.
            unsafe { (views.rtvs.GetCPUDescriptorHandleForHeapStart(), views.dsvs.GetCPUDescriptorHandleForHeapStart()) }
        })
    }

    /// A host render target view of `resource` in this thread's render
    /// target slot `slot` (below [`TARGET_SLOTS`]), valid until it is
    /// recorded or this thread makes another view at that slot
    /// ([`TargetViews`]).
    pub(crate) fn rtv(
        &self,
        slot: u32,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(slot < TARGET_SLOTS, "render target slot {slot}");
        // (A list binds no more targets than there are slots.)
        let slot = slot % TARGET_SLOTS;
        // A view of a mip or slice the host texture does not have is a
        // typed null view instead (`descriptor::host::in_texture`: a render
        // target view's description is laid out as an unordered access
        // view's): the host would draw into memory that is not the
        // texture's.
        let resource = match (resource, desc) {
            (Some(texture), Some(d))
                if !crate::descriptor::host::in_texture(
                    texture,
                    &crate::descriptor::host::view_words(d),
                    2,
                    true,
                ) =>
            {
                None
            }
            _ => resource,
        };
        // SAFETY: a slot of this thread's heap and a live resource, or none
        // with a description (a typed null view).
        unsafe {
            let mut handle = self.target_views().0;
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource` in this thread's depth slot, valid
    /// until it is recorded or this thread makes another depth view
    /// ([`TargetViews`]).
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: this thread's depth slot and a live resource.
        unsafe {
            let handle = self.target_views().1;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

/// A submission's refreshes of host copies run on several threads, a copy
/// to a thread, when a flush holds four or more.
///
/// A submission brings some sixty copies up to date: for each, the pages
/// the title wrote are asked for and read through the kernel into the
/// copy. One after the other on the submitting thread that was the frame
/// line's "copies", 45-50 ms a frame, and the copies have nothing to do
/// with one another: each refresh writes its own copy and its own notes,
/// and reads title memory. So the copies of a flush are spread over the
/// threads kept for the snapshots (`crate::shadow::wide`). The write-watch
/// journal and the guards are behind their own locks, as they are for the
/// title's threads.
const WIDE_FROM: usize = 4;

/// Since the last frame-rate line: flushes spread
/// over threads, their wall time (us), their jobs (a copy each), the jobs'
/// summed time, the longest job of each flush summed, and the time the
/// submitting thread spent in jobs itself.
static WIDE_REFRESH: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    refreshes: Vec<Gathered>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: FastMap<usize, usize>,
}

/// What a batch has gathered for one copy.
struct Gathered {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// The span that covers its plain refreshes (`Step::Refresh`; `from >
    /// to`: none).
    from: usize,
    to: usize,
    /// The ranges to bring up to date exactly (`Step::Exact`).
    exact: Vec<(usize, usize)>,
    /// With `LARP_ASK_WHY=1`: the plain refreshes (address, bytes, who
    /// asked) and the exact ones (`crate::askwhy`), in order.
    #[cfg(feature = "diagnostics")]
    members: Vec<(usize, usize, Ask)>,
    #[cfg(feature = "diagnostics")]
    exact_members: Vec<(usize, usize, Ask)>,
}

impl Batch {
    /// The copy's entry, made if it has none.
    fn entry(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> &mut Gathered {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let at = match self.index.get(&key) {
            Some(&at) => at,
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push(Gathered {
                    shadow: shadow.clone(),
                    from: usize::MAX,
                    to: 0,
                    exact: Vec::new(),
                    #[cfg(feature = "diagnostics")]
                    members: Vec::new(),
                    #[cfg(feature = "diagnostics")]
                    exact_members: Vec::new(),
                });
                self.refreshes.len() - 1
            }
        };
        &mut self.refreshes[at]
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize, ask: Ask) {
        let end = address + len;
        let r = self.entry(shadow);
        (r.from, r.to) = (r.from.min(address), r.to.max(end));
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            r.members.push((address, len, ask));
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = ask;
    }

    /// A range of `shadow`'s copy to bring up to date exactly
    /// (`Step::Exact`).
    fn add_exact(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize, ask: Ask) {
        let r = self.entry(shadow);
        r.exact.push((address, address + len));
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            r.exact_members.push((address, len, ask));
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = ask;
    }

    /// Whether a refresh of `shadow`'s copy is gathered.
    fn has(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        self.index.contains_key(&(std::sync::Arc::as_ptr(shadow) as usize))
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let gathered = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.shadow) as usize, at);
        }
        Self::update(gathered);
    }

    /// Brings what was gathered for a copy up to date, timed.
    fn update(gathered: Gathered) {
        let Gathered { shadow, from, to, .. } = &gathered;
        // (Plain refreshes there were: `from` is their lowest address.)
        if from <= to {
            // Why it asks (`crate::askwhy`).
            #[cfg(feature = "diagnostics")]
            let why = !gathered.members.is_empty();
            #[cfg(feature = "diagnostics")]
            if why {
                crate::askwhy::begin();
            }
            let started = std::time::Instant::now();
            let copied = shadow.update(*from, to - from);
            let us = started.elapsed().as_micros() as u64;
            #[cfg(feature = "diagnostics")]
            if why {
                crate::askwhy::end(shadow, *from, *to, &gathered.members, crate::askwhy::Unit::Update);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::range(*from, to - from, us, 0);
            PREPARING[0].fetch_add(us, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
        if !gathered.exact.is_empty() {
            let started = std::time::Instant::now();
            let (ranges, copied, busy) = shadow.take_exact(&gathered.exact);
            let us = started.elapsed().as_micros() as u64;
            #[cfg(feature = "diagnostics")]
            crate::rootsize::taken_exact(ranges, copied as u64, busy as u64, us);
            #[cfg(not(feature = "diagnostics"))]
            let _ = (ranges, busy);
            #[cfg(feature = "diagnostics")]
            if !gathered.exact_members.is_empty() {
                let low = gathered.exact.iter().map(|r| r.0).min().unwrap_or(0);
                let high = gathered.exact.iter().map(|r| r.1).max().unwrap_or(0);
                crate::askwhy::end(shadow, low, high, &gathered.exact_members, crate::askwhy::Unit::Exact);
            }
            PREPARING[0].fetch_add(us, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first.
    fn title_written(&mut self) {
        self.flush();
    }

    fn flush(&mut self) {
        let _zone = larp_tracy::zone!("flush: refreshes");
        self.index.clear();
        let _phase = crate::vmcalls::enter(if self.refreshes.len() >= WIDE_FROM {
            crate::vmcalls::Phase::RefreshWide
        } else {
            crate::vmcalls::Phase::RefreshSmall
        });
        // One write-watch asking for the copies that lie close together,
        // not one per copy (skipped when `ask_once` already covers the submission).
        let ahead = self.refreshes.len() > 1 && !crate::watch::kept();
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.from <= r.to && !r.shadow.unwatched())
                .map(|r| (r.from, r.to))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if self.refreshes.len() >= WIDE_FROM {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            // Diagnostics ([`WIDE_REFRESH`]): each job's time, the longest,
            // and the submitting thread's own share.
            let me = std::thread::current().id();
            let times = std::sync::Arc::new([const { std::sync::atomic::AtomicU64::new(0) }; 3]);
            let n = self.refreshes.len() as u64;
            let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                .refreshes
                .drain(..)
                .map(|gathered| {
                    let times = times.clone();
                    Box::new(move || {
                        let at = std::time::Instant::now();
                        Self::update(gathered);
                        let us = at.elapsed().as_micros() as u64;
                        times[0].fetch_add(us, Ordering::Relaxed);
                        times[1].fetch_max(us, Ordering::Relaxed);
                        if std::thread::current().id() == me {
                            times[2].fetch_add(us, Ordering::Relaxed);
                        }
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            crate::shadow::wide_run(jobs);
            let wall = started.elapsed().as_micros() as u64;
            for (i, v) in [1, wall, n, times[0].load(Ordering::Relaxed), times[1].load(Ordering::Relaxed), times[2].load(Ordering::Relaxed)]
                .into_iter()
                .enumerate()
            {
                WIDE_REFRESH[i].fetch_add(v, Ordering::Relaxed);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            for gathered in self.refreshes.drain(..) {
                Self::update(gathered);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
#[track_caller]
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    let _zone = larp_tracy::zone_fine!("copy of title memory");
    // A title copy to or from a piece's address (`crate::pieces`) is made
    // on the card (`crate::list` `copy_owned`); here it is refused.
    if title_dst && (crate::pieces::holds(dst as u64, len as u64) || crate::pieces::holds(src as u64, len as u64)) {
        crate::pieces::refused(crate::pieces::Refused::TitleCopy, dst as u64, len as u64);
        return;
    }
    // Into a live piece's system copy: the piece does not see it (counted).
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::pieces::ours(dst as usize, len, crate::pieces::Ours::TitleCopy);
    }
    // A source in a buffer the GPU owns (`crate::wcheap`): its bytes there
    // are not the GPU's; counted by reader.
    if crate::regions::touches_taken(src as usize, len) {
        crate::regions::stale_read(src as usize, len, std::panic::Location::caller());
    }
    if len == 0 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, len);
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::regions::into(dst as usize, len);
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (one run: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // The kernel writes the destination: it must not be guarded. Its
    // consumers are told when this is dropped, at the function's end,
    // whichever way below the bytes went in.
    let _written = title_dst.then(|| {
        // A title copy carried out in title memory: buffer objects of
        // `crate::bufobj`'s class there leave it.
        crate::bufobj::layer_writes(dst as usize, len);
        crate::watch::writing(dst as usize, len)
    });
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    // Into title memory: through the kernel (its protection is the
    // title's, or ours just given back; `crate::safecopy` reads in place
    // only into memory of ours).
    let whole = read_to(src, dst, len, !title_dst);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len, !title_dst);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    let _zone = larp_tracy::zone!("read around unmapped pages");
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining, true);
            break;
        }
        // Diagnostics: a guard page in a copy's range (a thread's stack
        // beside title memory), said once per region.
        #[cfg(feature = "diagnostics")]
        if info.State == MEM_COMMIT && info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0 {
            static SAID: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            if said.len() < 64 && !said.contains(&(info.AllocationBase as usize)) {
                said.push(info.AllocationBase as usize);
                tracing::debug!(
                    copy = format_args!("{:#x}+{:#x}", src as usize, len),
                    region = format_args!("{:#x}+{:#x}", info.BaseAddress as usize, info.RegionSize),
                    allocation = format_args!("{:#x}", info.AllocationBase as usize),
                    "title memory copies: a copy spans a guard page, read as zeros (said once per region, the first 64)"
                );
            }
        }
        // A guard page (a thread's stack beside title memory)
        // holds nothing of the title's GPU data: zeros, without touching it
        // (reading it takes the guard off, or overflows a stack). Two runs
        // found copies of title memory reaching ten guard pages at
        // the bottom of thread stacks (a window at 0, windows in the low
        // heaps), each read through the kernel.
        let guard = info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0;
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS || guard {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n, true);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize, in_place: bool) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read_to(at as *const u8, to, n, in_place) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read_to(at as *const u8, to, n, in_place) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// The flights in `line`, oldest first.
fn flights_of(line: &Line) -> Vec<&Flight> {
    line.line
        .iter()
        .filter_map(|l| match l {
            Late::Run(flight) => Some(flight),
            _ => None,
        })
        .collect()
}

/// Says `flights` (oldest first, the order they land in; each host queue
/// runs its own in that order): their numbers, then each one's lists in
/// the order they run, each with its
/// pipelines (the title's programs it binds, and of the layer's own passes
/// the host ray-tracing builds and position copies) and, for the
/// first `noted` flights in a diagnostics build, the commands it noted
/// (`LARP_D3D12_DRED`). `what` heads every line; `error` says them as
/// errors, else as warnings.
fn say_flights(flights: &[&Flight], what: &str, noted: usize, error: bool) {
    macro_rules! say {
        ($($t:tt)*) => {
            if error { tracing::error!($($t)*) } else { tracing::warn!($($t)*) }
        };
    }
    let numbers: Vec<u64> = flights.iter().map(|f| f.number).collect();
    say!("{what}: {} flights, oldest first (the order they land in): submissions {numbers:?}", flights.len());
    for (i, f) in flights.iter().enumerate() {
        #[cfg(not(feature = "diagnostics"))]
        let _ = (i, noted);
        for (k, &n) in f.order.iter().enumerate() {
            let Some(list) = f.lists.get(n).map(crate::list::Detached::host) else { continue };
            let pipelines = list.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone();
            #[cfg(feature = "diagnostics")]
            let notes = list.notes.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            let count = format!("{} commands noted, ", notes.len());
            #[cfg(not(feature = "diagnostics"))]
            let count = "";
            say!(
                "{what}, submission {} ({} queue, fence {}), list {n} ({} of {} as they run): {count}pipelines {pipelines:?}",
                f.number,
                crate::queues::name(f.queue),
                f.fence,
                k + 1,
                f.order.len()
            );
            #[cfg(feature = "diagnostics")]
            if i < noted {
                for note in notes.iter().take(400) {
                    say!("{what}, submission {}, list {n} command: {}", f.number, note.0.chars().take(6000).collect::<String>());
                }
            }
        }
    }
}

/// Diagnostics: the flights the card has not finished, as the line holds
/// them now, each with its lists' pipelines and host queue, and the first
/// one's noted commands (each host queue runs its flights in order, so the
/// card stands in that one or in the first of the other queue's). Said
/// when a wait for the card does not end ([`wait_card`]).
#[cfg(feature = "diagnostics")]
fn unfinished_flights() {
    let line = line();
    let flights = flights_of(&line);
    if flights.is_empty() {
        tracing::warn!("unfinished: no flight in the line");
        return;
    }
    say_flights(&flights, "unfinished", 1, false);
}

/// Diagnostics: the rest of a wait for the card that already took long, in
/// 1 s slices; a removed host device ends the run here. With vkd3d-proton's
/// fault report or breadcrumbs on (`VKD3D_CONFIG=fault`, `breadcrumbs`) a
/// removed device's fences stay where they were (its `command.c`,
/// `d3d12_device_removed_unblocks_fences`), so the wait would never end.
#[cfg(feature = "diagnostics")]
fn wait_long(event: HANDLE, what: &str) {
    loop {
        // SAFETY: an event of ours.
        if unsafe { WaitForSingleObject(event, 1000) } != windows::Win32::Foundation::WAIT_TIMEOUT {
            return;
        }
        // SAFETY: a plain query.
        if let Some(host) = host()
            && unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        {
            fail(format_args!("host GPU device removed while {what} waited for the card"));
        }
    }
}

/// Waits for `event`, which the card sets at a fence value. With the
/// debugging aids, a wait of more than 10 s is said (once per wait, and
/// again when it ends): a title that stops making frames with no other
/// line then shows whether the card is what it waits for (a shader that
/// does not end, a fence nothing signals) or not; a removed device found
/// after that ends the run ([`wait_long`]).
fn wait_card(event: HANDLE, what: &'static str) {
    let _noted = crate::stall::doing(crate::stall::Doing::CardWait, 0);
    #[cfg(feature = "diagnostics")]
    {
        let started = std::time::Instant::now();
        // SAFETY: an event of ours.
        if unsafe { WaitForSingleObject(event, 10_000) } != windows::Win32::Foundation::WAIT_TIMEOUT {
            return;
        }
        tracing::warn!(what, "card wait: not ended after 10 s");
        unfinished_flights();
        wait_long(event, what);
        tracing::warn!(what, ms = started.elapsed().as_millis() as u64, "card wait: ended after all");
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = what;
        // SAFETY: an event of ours.
        unsafe { WaitForSingleObject(event, INFINITE) };
    }
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
#[track_caller]
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    // In a buffer the GPU owns (`crate::wcheap`): counted by reader.
    if crate::regions::touches_taken(src as usize, dst.len()) {
        crate::regions::stale_read(src as usize, dst.len(), std::panic::Location::caller());
    }
    read_title(src, dst)
}

/// [`read_into`] with no count of reads inside buffers the GPU owns: for
/// the one reader that is meant to read them, the upload of a taken
/// buffer's bytes to its copy on the card (`crate::shadow`).
pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, dst.len());
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_to(src, dst, len, true)
}

/// [`read`]; in place ([`crate::safecopy`]) only with `in_place` (the
/// destination is memory of ours) and where the source is known readable.
fn read_to(src: *const u8, dst: *mut u8, len: usize, in_place: bool) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // In place, with no call into the system (`crate::safecopy`), where
    // the source is known readable; else the kernel, as before.
    if in_place && crate::safecopy::read(src, dst, len) {
        return true;
    }
    if !in_place {
        crate::safecopy::not_in_place(0, len);
        crate::safecopy::step_read(crate::safecopy::how::TITLE_DST);
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    // (timed with `crate::vmcalls` in diagnostics builds)
    crate::vmcalls::timed(
        || unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) },
        |_| crate::vmcalls::Vm::Read,
    ) != 0
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether we run under Wine (ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // Under Wine, writes into our own process (`NtWriteVirtualMemory`,
    // `WriteProcessMemory`) are wineserver requests, thousands a second
    // in gameplay behind one busy server thread; a read of our own process
    // is copied in place, and checks that its destination is writable
    // first. So there the write is a read from the host copy into the
    // title page.
    let wine = on_wine();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        if wine {
            // SAFETY: the source is our mapped host copy; Wine checks the
            // destination before it copies.
            return unsafe {
                ReadProcessMemory(GetCurrentProcess(), from.cast(), at as _, n, &mut done) != 0
            };
        }
        // Elsewhere with the kernel's own call (`NtWriteVirtualMemory`) and
        // not `WriteProcessMemory`, which first asks what the pages are (as
        // `VirtualQuery` does: about 2 ms a call in the title's big pools,
        // see [`copy_mapped`]): putting back what shaders wrote cost
        // 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their
        // size.
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination and writes nothing it cannot (the caller opened its
        // guards: `crate::watch::writing`).
        unsafe { NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0 }
    };
    // (timed with `crate::vmcalls` in diagnostics builds)
    let write = |at: usize, n: usize| crate::vmcalls::timed(|| write(at, n), |_| crate::vmcalls::Vm::Write);
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if !write(at, n) {
                    crate::shadow::race(7, || format!("our write into title memory at {at:#x}+{n:#x} failed"));
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn read_back_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        // A piece of a heap of ours (`crate::heaps`): a copy fills what is
        // read from it.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::ReadBack,
            pool,
            size,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            note_buffer("read-back", &buffer, size);
            return Some(buffer);
        }
        crate::made::at("read-back buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                note_buffer("read-back", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no read-back buffer");
                None
            }
        }
    }

    /// A buffer in the upload heap, mapped for writing, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn upload_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        // A piece of a heap of ours (`crate::heaps`): the CPU fills what it
        // sends, so what the piece held before does not matter.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Upload,
            pool,
            size,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live upload buffer, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                note_buffer("upload", &buffer, size);
                return Some((buffer, data.cast()));
            }
        }
        crate::made::at("upload buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    note_buffer("upload", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// The window the swap chain shows the picture in; 0 before there is one.
static SHOWN_IN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Client-area dimensions (`[width, height]`) of the window the swap chain presents into.
pub(crate) fn shown_client_size() -> Option<[u32; 2]> {
    let hwnd = HWND(SHOWN_IN.load(Ordering::Acquire) as *mut _);
    if hwnd.0.is_null() {
        return None;
    }
    let mut rc = RECT::default();
    // SAFETY: plain client-rect query on the presentation window.
    if unsafe { GetClientRect(hwnd, &mut rc) }.is_err() {
        return None;
    }
    let w = (rc.right - rc.left).max(0) as u32;
    let h = (rc.bottom - rc.top).max(0) as u32;
    (w > 0 && h > 0).then_some([w, h])
}

/// The DPI of the monitor the picture's window is on, and the height of the
/// window's client area in that monitor's pixels: for the size of what the
/// layer draws over the picture (`crate::overlay`). Asked as a thread that
/// knows each monitor's DPI, whatever the process declared of itself (one
/// that declared nothing is told 96 and a client area scaled to match).
pub(crate) fn shown_dpi() -> Option<(u32, u32)> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
    use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    #[link(name = "shcore")]
    unsafe extern "system" {
        fn GetDpiForMonitor(monitor: *mut std::ffi::c_void, kind: u32, x: *mut u32, y: *mut u32) -> i32;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    /// `MDT_EFFECTIVE_DPI`.
    const EFFECTIVE: u32 = 0;
    let hwnd = HWND(SHOWN_IN.load(Ordering::Acquire) as *mut _);
    if hwnd.0.is_null() {
        return None;
    }
    // SAFETY: plain queries of a window of this process; the thread's
    // context is put back as it was.
    unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let (mut x, mut y) = (0u32, 0u32);
        let asked = GetDpiForMonitor(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST).0, EFFECTIVE, &mut x, &mut y);
        let mut client = RECT::default();
        let sized = GetClientRect(hwnd, &mut client);
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        (asked >= 0 && y > 0 && sized.is_ok() && client.bottom > client.top).then(|| (y, (client.bottom - client.top) as u32))
    }
}

/// The result of a swap chain's Present: one other than plain success is
/// said once for each result, since a swap chain that shows nothing says
/// why only there.
pub(crate) fn presented(result: windows::core::HRESULT) {
    crate::overlay::perf::presented();
    if result.0 == 0 {
        return;
    }
    static SAID: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&result.0) {
        said.push(result.0);
        tracing::warn!(
            result = format_args!("{:#010x}", result.0 as u32),
            message = %result.message(),
            "swap chain: Present did not plainly succeed (said once per result)"
        );
    }
}

/// What a list notes as its last use of a texture for every use that
/// reads it ([`use_class`]): by shaders through a view (both shader read
/// states), by a depth view that writes no plane (the depth read state),
/// as a copy's or resolve's source. One for every read: a depth texture
/// one draw tests and another's shaders read is used the same way by
/// both.
pub(crate) const TEXTURE_READ: u32 = 0x20 | 0x40 | 0x80;

/// A use that needs legacy state `state` as a list notes it
/// (`HostList::uses`): the state for one that writes the texture,
/// [`TEXTURE_READ`] for one that reads it.
pub(crate) fn use_class(state: u32) -> u32 {
    if state & WRITE_STATES != 0 { state } else { TEXTURE_READ }
}

/// `state` without the bits a host texture's flags `flags` forbid: the
/// console lets the title name states its own resources allow (unordered
/// access on a depth target, whose host copy cannot have both).
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in seven runs, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::debug!(
                "card memory: the system changed its budget from {} MB to {} MB (frame {}); at the last look {} MB of \
                 the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Whether the host GPU adapter is an AMD GPU (`VendorId == 0x1002`).
    pub(crate) fn is_amd(&self) -> bool {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.VendorId == 0x1002)
    }

    /// Whether the host GPU adapter is a discrete NVIDIA GPU (`VendorId == 0x10de`).
    pub(crate) fn is_discrete_nvidia(&self) -> bool {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.VendorId == 0x10de && d.DedicatedVideoMemory > 0)
    }

    /// Whether the active adapter is a native Windows NVIDIA Blackwell GPU
    /// (used to scope `#249`'s `ptxas` OOM workaround away from Ada/Ampere `#1201`).
    pub(crate) fn is_nvidia_blackwell(&self) -> bool {
        static BLACKWELL: OnceLock<bool> = OnceLock::new();
        *BLACKWELL.get_or_init(|| {
            if on_wine() {
                return false;
            }
            let Some(adapter) = self.adapter.as_ref() else {
                return false;
            };
            // SAFETY: plain DXGI descriptor query on live adapter.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                return false;
            };
            if desc.VendorId != 0x10de {
                return false;
            }
            let len = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..len]);
            is_nvidia_blackwell_description(&name)
        })
    }

    /// NVIDIA display driver version (e.g. `61664` for `616.64`) on native
    /// Windows (`VendorId == 0x10de` and `!on_wine()`), via `IDXGIAdapter::CheckInterfaceSupport`.
    pub(crate) fn nvidia_driver_version(&self) -> Option<u32> {
        static VERSION: OnceLock<Option<u32>> = OnceLock::new();
        *VERSION.get_or_init(|| {
            if on_wine() {
                return None;
            }
            let adapter = self.adapter.as_ref()?;
            // SAFETY: plain DXGI descriptor query on live adapter.
            let desc = unsafe { adapter.GetDesc1() }.ok()?;
            if desc.VendorId != 0x10de {
                return None;
            }
            // SAFETY: queries the UMD version for IDXGIDevice on this adapter.
            let umd = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok()? as u64;
            let c = ((umd >> 16) & 0xffff) as u32;
            let d = (umd & 0xffff) as u32;
            Some((c % 10) * 10_000 + d)
        })
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    /// The host adapter's description string, or empty if unavailable.
    pub(crate) fn adapter_name(&self) -> String {
        let Some(adapter) = self.adapter.as_ref() else { return String::new() };
        // SAFETY: plain query of a live adapter.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else { return String::new() };
        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        String::from_utf16_lossy(&desc.Description[..end])
    }

    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::debug!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    /// [`Host::shared_buffer`] for a taker that writes every byte it later
    /// reads: a piece of a heap of ours (`crate::heaps`), not zeroed; a
    /// committed one where none can be placed.
    #[track_caller]
    pub(crate) fn shared_scratch(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Shared,
            pool,
            size,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live buffer in memory the CPU maps, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                return Some((buffer, data.cast()));
            }
        }
        self.shared_buffer(pool, size)
    }

    /// A buffer in system memory the CPU maps and shaders read and write,
    /// counted in `pool` (`crate::hostmem`); committed, so zeroed.
    #[track_caller]
    pub(crate) fn shared_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if pool == Pool::Copies
            && let Some(b) = crate::heaps::fresh_buffer(
                &self.device,
                crate::heaps::Kind::Shared,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        {
            let mut data = std::ptr::null_mut();
            // SAFETY: freshly placed CPU-visible write-back buffer.
            if unsafe { b.Map(0, None, Some(&mut data)) }.is_ok() {
                MADE[2].fetch_add(1, Ordering::Relaxed);
                MADE[3].fetch_add(size, Ordering::Relaxed);
                note_buffer("shared", &b, size);
                return Some((b, data.cast()));
            }
        }
        crate::made::at("shared buffer", size);
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    note_buffer("shared", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no shared buffer");
                None
            }
        }
    }

    /// A buffer in the card's memory that the CPU maps (write-combined, over
    /// the bus: the CPU should write it and not read it) and shaders read,
    /// if the host has such heaps (`GPUUploadHeapSupported`; a large BAR).
    /// Starts in the common state. Counted in `pool` (`crate::hostmem`).
    pub(crate) fn card_mapped_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.card_mapped_buffer_as(pool, size, false)
    }

    /// [`Host::card_mapped_buffer`], with `uav` one shaders may also write
    /// (unordered access). Uses `D3D12_HEAP_TYPE_GPU_UPLOAD` when advertised,
    /// or opt-in NVAPI CPU-visible VRAM (`nvapi_cvv = on` / `LARP_CVV=1`) on
    /// discrete NVIDIA cards whose BAR1 exceeds 256 MiB (e.g. RTX 20 Turing
    /// with expanded BAR1 or Windows 10 / pre-24H2 RTX 30/40/50 with ReBAR).
    pub(crate) fn card_mapped_buffer_as(
        &self,
        pool: Pool,
        size: u64,
        uav: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        #[derive(Clone, Copy)]
        enum Kind {
            GpuUpload,
            Cvv,
        }
        static KIND: OnceLock<Option<Kind>> = OnceLock::new();
        let kind = (*KIND.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: a plain query into a struct of its size.
            let asked = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            if asked.is_ok() && options.GPUUploadHeapSupported.as_bool() {
                tracing::info!(supported = true, way = "GPU_UPLOAD", "card memory the CPU maps");
                crate::nvapi::note_status("D3D12 GPU_UPLOAD already active (CVV not needed)");
                Some(Kind::GpuUpload)
            } else if self.is_discrete_nvidia()
                && let Some(total) = crate::nvapi::cpu_visible_vidmem(&self.device)
            {
                if crate::nvapi::has_expanded_bar(total) {
                    let mib = total >> 20;
                    tracing::info!(
                        supported = true,
                        way = "NVAPI CVV",
                        cvv_mib = mib,
                        "card memory the CPU maps"
                    );
                    crate::nvapi::note_status(format!("active: NVAPI CVV ({mib} MiB BAR1)"));
                    Some(Kind::Cvv)
                } else {
                    let mib = total >> 20;
                    tracing::info!(
                        supported = false,
                        cvv_mib = mib,
                        "card memory the CPU maps (NVAPI CVV is not larger than 256 MiB)"
                    );
                    crate::nvapi::note_status(format!("inactive: BAR1 only {mib} MiB (needs > 256 MiB)"));
                    None
                }
            } else {
                tracing::info!(supported = false, "card memory the CPU maps");
                crate::nvapi::note_status("off or unavailable");
                None
            }
        }))?;
        if matches!(kind, Kind::GpuUpload)
            && pool == Pool::Bind
            && !uav
            && let Some((buffer, data)) = crate::heaps::fresh_gpu_upload_buffer(&self.device, size, false)
        {
            note_buffer("mapped in the card's memory", &buffer, size);
            return Some((buffer, data));
        }
        let reported_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        // Keep `placed_heap` declared before `buffer` so on any error path `buffer` drops first.
        let mut placed_heap: Option<ID3D12Heap> = None;
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            let created = match kind {
                Kind::GpuUpload => self.device.CreateCommittedResource(
                    &reported_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                ),
                Kind::Cvv => {
                    let heap = crate::nvapi::create_cpu_visible_heap(&self.device, size);
                    match heap {
                        Ok(heap) => {
                            let r = self.device.CreatePlacedResource(
                                &heap,
                                0,
                                &desc,
                                D3D12_RESOURCE_STATE_COMMON,
                                None,
                                &mut buffer,
                            );
                            placed_heap = Some(heap);
                            r
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            created.and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                if let Some(heap) = &placed_heap {
                    // Keep the NVAPI CVV heap alive at least as long as its placed buffer.
                    const CVV_HEAP_KEY: windows::core::GUID =
                        windows::core::GUID::from_u128(0x4f78_1c83_9b0a_4d62_a3f1_28e9_6c0d_5a11);
                    b.SetPrivateDataInterface(&CVV_HEAP_KEY, heap)?;
                }
                b.Map(0, None, Some(&mut data))
            })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &reported_heap, b);
                    note_buffer("mapped in the card's memory", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no buffer in the card's memory that the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        if pool == Pool::Copies
            && let Some(b) = crate::heaps::fresh_buffer(
                &self.device,
                crate::heaps::Kind::Card,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        {
            MADE[4].fetch_add(1, Ordering::Relaxed);
            MADE[5].fetch_add(size, Ordering::Relaxed);
            note_buffer("unordered access", &b, size);
            return Some(b);
        }
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                note_buffer("unordered access", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no unordered-access buffer");
                None
            }
        }
    }

    /// Title memory synchronized with enhanced barriers. Creating the buffer
    /// with an initial layout keeps copies and shader accesses in the same
    /// barrier model, including when a copy destination becomes a source in
    /// one ExecuteCommandLists scope.
    pub(crate) fn owned_title_buffer(
        &self,
        size: u64,
        placement: Option<(&ID3D12Heap, u64)>,
    ) -> Option<ID3D12Resource> {
        let device = self.device.cast::<ID3D12Device10>().ok()?;
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        if placement.is_none()
            && size > crate::ownedslab::LARGEST
            && let Some((heap, offset)) = crate::heaps::take_fresh(&self.device, crate::heaps::Kind::Card, size)
        {
            let mut placed_buf: Option<ID3D12Resource> = None;
            // SAFETY: live zeroed heap and an exclusively owned, never-reused 64 KiB-aligned slice.
            let ok = unsafe {
                device.CreatePlacedResource2(
                    &heap,
                    offset,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    &mut placed_buf,
                )
            }
            .is_ok();
            if ok && let Some(b) = placed_buf.take() && crate::poolheap::hold(&b, &heap) {
                MADE[4].fetch_add(1, Ordering::Relaxed);
                MADE[5].fetch_add(size, Ordering::Relaxed);
                note_buffer("unordered access", &b, size);
                return Some(b);
            }
            // Drop any partially-created resource before `heap` drops, then fall through to committed.
            drop(placed_buf);
        }
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a plain buffer, with a live heap for a placed allocation.
        let made = unsafe {
            if let Some((heap, offset)) = placement {
                device.CreatePlacedResource2(heap, offset, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut buffer)
            } else {
                crate::made::at("card buffer", size);
                MADE[4].fetch_add(1, Ordering::Relaxed);
                MADE[5].fetch_add(size, Ordering::Relaxed);
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                device.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut buffer,
                ).map(|()| {
                    if let Some(buffer) = &buffer {
                        crate::hostmem::committed(Pool::Copies, &heap, buffer);
                        note_buffer("unordered access", buffer, size);
                    }
                })
            }
        };
        match made {
            Ok(()) => buffer,
            Err(error) => {
                tracing::warn!(%error, size, placed = placement.is_some(), "host buffers: no GPU-owned title buffer");
                None
            }
        }
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes (a multiple of
    /// 64 KiB) placed over the whole of a heap of its own in the card's
    /// memory, with the heap: the buffer's bytes are the heap's, so a
    /// further buffer placed in the heap shows the same bytes from another
    /// first byte ([`Host::uav_buffer_from`]). Zeroed, as a committed buffer
    /// is: the heap is new and made zeroed. The heap is counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer_in_heap(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, ID3D12Heap)> {
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size.max(1),
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let heap = match made.ok().and(heap) {
            Some(heap) => heap,
            None => {
                tracing::warn!(size, "host buffers: no heap in the card's memory for an unordered-access buffer");
                return None;
            }
        };
        crate::hostmem::heap(pool, &heap);
        let buffer = self.uav_buffer_from(&heap, 0, size)?;
        note_buffer("unordered access, over a heap of its own", &buffer, size);
        Some((buffer, heap))
    }

    /// Allocates a `D3D12_HEAP_TYPE_GPU_UPLOAD` heap of `size` bytes (when
    /// supported by `D3D12_FEATURE_D3D12_OPTIONS16::GPUUploadHeapSupported`),
    /// places an `ALLOW_UNORDERED_ACCESS` buffer at offset 0 (so `Shadow::on_element`
    /// can place grid-aligned views in the same heap), and persistently maps it
    /// for CPU write-combined stores directly into local VRAM.
    #[track_caller]
    pub(crate) fn uav_gpu_upload_buffer_in_heap(
        &self,
        pool: Pool,
        size: u64,
    ) -> Option<(ID3D12Resource, ID3D12Heap, *mut u8)> {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        // SAFETY: plain feature query into a struct of its size.
        let ok = unsafe {
            self.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok();
        if !ok || !options.GPUUploadHeapSupported.as_bool() {
            return None;
        }
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size.max(1),
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let heap = match made.ok().and(heap) {
            Some(heap) => heap,
            None => {
                tracing::warn!(size, "host buffers: GPU_UPLOAD heap creation failed for fed heap; falling back to DEFAULT");
                return None;
            }
        };
        let buffer = self.uav_buffer_from(&heap, 0, size)?;
        let no_read = D3D12_RANGE { Begin: 0, End: 0 };
        let mut data = std::ptr::null_mut();
        // SAFETY: mapping a live GPU_UPLOAD buffer for CPU writes only (`no_read`).
        if let Err(e) = unsafe { buffer.Map(0, Some(&no_read), Some(&mut data)) } {
            tracing::warn!(error = %e, size, "host buffers: GPU_UPLOAD fed heap map failed; falling back to DEFAULT");
            return None;
        }
        if data.is_null() {
            tracing::warn!(size, "host buffers: GPU_UPLOAD fed heap Map returned null pointer; falling back to DEFAULT");
            return None;
        }
        crate::made::at("card buffer (GPU_UPLOAD)", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        crate::hostmem::heap(pool, &heap);
        note_buffer("unordered access, over a GPU_UPLOAD heap of its own", &buffer, size);
        Some((buffer, heap, data.cast::<u8>()))
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes placed at byte
    /// `from` (a multiple of 64 KiB) of `heap`, a heap of
    /// [`Host::uav_buffer_in_heap`]'s: it takes no memory of its own and
    /// shows the heap's bytes from `from` on.
    pub(crate) fn uav_buffer_from(&self, heap: &ID3D12Heap, from: u64, size: u64) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation in a live heap.
        let made =
            unsafe { self.device.CreatePlacedResource(heap, from, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, from, size, "host buffers: no unordered-access buffer placed in its heap");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (with
/// `LARP_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    let mut text = String::new();
    for (i, r) in runs.iter().enumerate() {
        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
        for (n, _) in notes.iter().rev().take(6).rev() {
            text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
        }
    }
    text
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads.
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`, `HostList::note_program`: with
/// device-removed data on).
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th.
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("larp-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if alt_enter(hwnd.0, message, wparam.0, lparam.0) {
        return LRESULT(0);
    }
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// For the procedure of a window (the title's, through `larp-hle`, or
/// ours), before anything else sees `message`: true if it is Alt+Enter in
/// the window the picture is shown in, which then goes no further. The key
/// switches that window between how it was and a borderless window over
/// its monitor ([`switch_borderless`]). The swap chain is not touched: its
/// buffers keep the title's size and stretch to the window, as they do to
/// a window of any size, so neither the copy into them nor frame
/// generation (made for the picture's size) is told anything.
/// Private message posted from the render thread to switch `hwnd` to
/// borderless fullscreen safely on its own Win32 message-loop thread.
const WM_APP_BORDERLESS: u32 = 0x8000 + 0x4C;
/// The window back as it was, if it is borderless ([`set_borderless`]).
const WM_APP_WINDOWED: u32 = 0x8000 + 0x4D;

/// Makes the shown window borderless over its monitor (`on`) or puts it
/// back as it was, as Alt+Enter does, on the window's own thread. False if
/// no window is shown yet.
pub fn set_borderless(on: bool) -> bool {
    let hwnd = SHOWN_IN.load(Ordering::Acquire);
    if hwnd == 0 {
        return false;
    }
    let message = if on { WM_APP_BORDERLESS } else { WM_APP_WINDOWED };
    // SAFETY: a plain post to the window the swap chain was made for.
    unsafe {
        windows::Win32::UI::WindowsAndMessaging::PostMessageW(
            Some(HWND(hwnd as *mut std::ffi::c_void)),
            message,
            windows::Win32::Foundation::WPARAM(0),
            windows::Win32::Foundation::LPARAM(0),
        )
        .is_ok()
    }
}

pub fn alt_enter(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> bool {
    if message == WM_APP_BORDERLESS {
        if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    if message == WM_APP_WINDOWED {
        if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    // Alt held: bit 29 of the key's flags.
    const ALT: isize = 1 << 29;
    // The key was already down: a repeat.
    const REPEAT: isize = 1 << 30;
    const VK_RETURN: usize = 0x0D;
    let enter = match message {
        WM_SYSKEYDOWN => wparam == VK_RETURN,
        // The character the key makes, which the default procedure would
        // turn into the window menu's key.
        WM_SYSCHAR => wparam == usize::from(b'\r'),
        _ => false,
    };
    if !enter || lparam & ALT == 0 || hwnd as usize != SHOWN_IN.load(Ordering::Acquire) {
        return false;
    }
    if message == WM_SYSKEYDOWN && lparam & REPEAT == 0 {
        switch_borderless(HWND(hwnd));
    }
    true
}

/// How a window was before [`switch_borderless`] made it cover its monitor.
struct Windowed {
    hwnd: usize,
    style: isize,
    ex_style: isize,
    placement: WINDOWPLACEMENT,
}

// SAFETY: a window's handle as a number and plain values.
unsafe impl Send for Windowed {}

static WINDOWED: Mutex<Option<Windowed>> = Mutex::new(None);

/// Makes `hwnd` a borderless window over the monitor it is on, or, if it
/// is one, puts back its frame, place and size. On the window's thread.
fn switch_borderless(hwnd: HWND) {
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
    // Not held while the window is moved: that sends it messages.
    let was = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).take();
    // SAFETY: our caller's window, on its own thread; plain calls on it.
    unsafe {
        if let Some(was) = was.filter(|w| w.hwnd == hwnd.0 as usize) {
            SetWindowLongPtrW(hwnd, GWL_STYLE, was.style);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, was.ex_style);
            let _ = SetWindowPlacement(hwnd, &was.placement);
            // The frame put back is drawn.
            let _ = SetWindowPos(
                hwnd,
                None,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
            );
            tracing::debug!("Alt+Enter: the window is back as it was");
            return;
        }
        let mut placement = WINDOWPLACEMENT { length: size_of::<WINDOWPLACEMENT>() as u32, ..Default::default() };
        let mut monitor = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
        if GetWindowPlacement(hwnd, &mut placement).is_err()
            || !GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut monitor).as_bool()
        {
            tracing::warn!("Alt+Enter: the window's place or its monitor is not known; the window stays as it is");
            return;
        }
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let frame = WS_OVERLAPPEDWINDOW.0 as isize;
        let edges = (WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE).0 as isize;
        SetWindowLongPtrW(hwnd, GWL_STYLE, style & !frame);
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style & !edges);
        let m = monitor.rcMonitor;
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOP),
            m.left,
            m.top,
            m.right - m.left,
            m.bottom - m.top,
            SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
        );
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(Windowed { hwnd: hwnd.0 as usize, style, ex_style, placement });
        tracing::debug!(
            left = m.left,
            top = m.top,
            width = m.right - m.left,
            height = m.bottom - m.top,
            "Alt+Enter: the window covers its monitor, without a frame"
        );
    }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("larp");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("larp"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

mod list;
pub(crate) mod present;
use present::Presenter;
pub(crate) use present::present_flags;

pub(crate) fn is_nvidia_blackwell_description(description: &str) -> bool {
    let upper = description.to_ascii_uppercase();
    if upper.contains("BLACKWELL") {
        return true;
    }
    if upper.contains("QUADRO")
        || upper.contains("RTX 5000")
        || upper
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| w == "ADA")
    {
        return false;
    }
    upper.contains("RTX 50")
}

#[cfg(test)]
pub(crate) mod wait_test_support;

/// The buffer objects already sent up in this submission. About two a
/// submission (14,768 sends over 6,971 submissions in a 30 s capture), so an
/// inline distinct array (zero heap alloc) that spills to a reusable `FastSet`
/// on burst submissions and returns to the inline path on [`Self::clear`].
const SENT_ONCE_SMALL_CAP: usize = 16;

struct SentOnce<T> {
    small: [usize; SENT_ONCE_SMALL_CAP],
    len: usize,
    overflow: Option<FastSet<usize>>,
    using_overflow: bool,
    _marker: std::marker::PhantomData<*const T>,
}

impl<T> SentOnce<T> {
    const fn new() -> Self {
        Self {
            small: [0; SENT_ONCE_SMALL_CAP],
            len: 0,
            overflow: None,
            using_overflow: false,
            _marker: std::marker::PhantomData,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        if self.using_overflow {
            if let Some(set) = &mut self.overflow {
                set.clear();
            }
            self.using_overflow = false;
        }
    }

    /// True the first time `object` (by allocation) is seen since [`Self::clear`].
    fn first(&mut self, object: &std::sync::Arc<T>) -> bool {
        let at = std::sync::Arc::as_ptr(object) as usize;
        if self.using_overflow {
            return self.overflow.as_mut().expect("overflow active").insert(at);
        }
        if self.small[..self.len].contains(&at) {
            return false;
        }
        if self.len < SENT_ONCE_SMALL_CAP {
            self.small[self.len] = at;
            self.len += 1;
            return true;
        }
        let set = self.overflow.get_or_insert_with(|| {
            FastSet::with_capacity_and_hasher(SENT_ONCE_SMALL_CAP * 2, Default::default())
        });
        for &p in &self.small[..self.len] {
            set.insert(p);
        }
        self.using_overflow = true;
        set.insert(at)
    }
}

thread_local! {
    static SENT_OBJECTS: std::cell::RefCell<SentOnce<crate::bufobj::Object>> = const { std::cell::RefCell::new(SentOnce::new()) };
    static OPEN_USES_LIST: std::cell::RefCell<Vec<std::sync::Arc<crate::bufobj::Object>>> = const { std::cell::RefCell::new(Vec::new()) };
    static OPEN_USES_UNIQUE: std::cell::RefCell<Vec<std::sync::Arc<crate::bufobj::Object>>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
mod sent_once_tests {
    use super::SentOnce;
    use std::sync::Arc;

    /// What the submission loop sends: each object once however many lists
    /// used it, distinct objects each once, and again after a clear.
    #[test]
    fn each_object_once_a_submission() {
        let shared = Arc::new(1u32);
        let (a, b) = (Arc::new(2u32), Arc::new(2u32)); // equal values, distinct objects
        let lists = [vec![shared.clone(), a.clone()], vec![shared.clone(), b.clone(), a.clone()]];
        let mut sent = SentOnce::new();
        let mut sends = 0;
        for list in &lists {
            sends += list.iter().filter(|o| sent.first(o)).count();
        }
        assert_eq!(sends, 3);
        sent.clear();
        assert!(sent.first(&shared), "a new submission sends it again");
    }

    /// Grouped duplicates stay within the inline path without spilling, and
    /// spilling past `SMALL_CAP` deduplicates accurately and returns to the
    /// inline path after `clear()`.
    #[test]
    fn sent_once_grouped_duplicates_and_spill_recovery() {
        let mut sent = SentOnce::new();
        let a = Arc::new(10u32);
        let b = Arc::new(20u32);
        let mut sends = 0;
        for _ in 0..64 {
            if sent.first(&a) {
                sends += 1;
            }
        }
        for _ in 0..64 {
            if sent.first(&b) {
                sends += 1;
            }
        }
        assert_eq!(sends, 2);
        assert!(!sent.using_overflow);

        sent.clear();
        let objs: Vec<Arc<u32>> = (0..32).map(Arc::new).collect();
        let mut unique = 0;
        for o in &objs {
            if sent.first(o) {
                unique += 1;
            }
        }
        assert_eq!(unique, 32);
        assert!(sent.using_overflow);
        // Duplicates across a second list in the same submission are skipped.
        for o in &objs {
            assert!(!sent.first(o));
        }

        // Clearing resets back to the inline path while keeping the set warm.
        sent.clear();
        assert!(!sent.using_overflow);
        assert!(sent.first(&objs[0]));
        assert!(!sent.first(&objs[0]));
        assert!(!sent.using_overflow);
    }

    #[test]
    fn sparse_tile_mappings_wait_only_before_unmaps() {
        let operations = |unmaps| {
            let calls = std::cell::RefCell::new(Vec::new());
            let record = |name| calls.borrow_mut().push(name);
            super::Host::send_tile_mappings(
                unmaps,
                || record("wait for copies"),
                || record("order graphics after compute"),
                || record("mark graphics send"),
                || record("update tile mappings"),
            );
            calls.into_inner()
        };
        assert_eq!(
            operations(true),
            ["wait for copies", "order graphics after compute", "update tile mappings"]
        );
        assert_eq!(
            operations(false),
            ["mark graphics send", "update tile mappings"]
        );
    }

    #[test]
    fn pre_batch_empty_is_noop() {
        let batch: super::PreSubmitCore<u32, u32, &'static str> = super::PreSubmitCore::default();
        let mut executed = 0usize;
        let mut kept = 0usize;
        let mut posts = Vec::new();
        let ran = batch
            .flush(
                |_| -> Result<(), &'static str> {
                    executed += 1;
                    Ok(())
                },
                |_, _| kept += 1,
                |p| posts.push(p),
            )
            .expect("empty batch flush should succeed");
        assert!(!ran);
        assert_eq!(executed, 0);
        assert_eq!(kept, 0);
        assert!(posts.is_empty());
    }

    #[test]
    fn pre_batch_non_gpu_post_runs_without_opening_list() {
        let mut batch: super::PreSubmitCore<u32, u32, &'static str> = super::PreSubmitCore::default();
        batch.push_post("mirrors");
        batch.push_post("texture_finish");
        let mut executed = 0usize;
        let mut kept = 0usize;
        let mut posts = Vec::new();
        let ran = batch
            .flush(
                |_| -> Result<(), &'static str> {
                    executed += 1;
                    Ok(())
                },
                |_, _| kept += 1,
                |p| posts.push(p),
            )
            .expect("non-GPU post flush should succeed");
        assert!(!ran);
        assert_eq!(executed, 0);
        assert_eq!(kept, 0);
        assert_eq!(posts, ["mirrors", "texture_finish"]);
    }

    #[test]
    fn pre_batch_coalesces_steps_in_order() {
        let mut batch: super::PreSubmitCore<std::cell::RefCell<Vec<&'static str>>, u32, &'static str> =
            super::PreSubmitCore::default();
        let mut opens = 0usize;
        let events: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());

        for (step, post) in [
            ("object_send", "post:object_send"),
            ("mips_send", "post:mips_send"),
            ("texture_drain", "post:texture_drain"),
            ("small_and_heap_send", "post:small_and_heap_send"),
        ] {
            let list = batch.open_or_get(|| {
                opens += 1;
                std::cell::RefCell::new(Vec::new())
            });
            list.borrow_mut().push(step);
            batch.push_post(post);
        }
        batch.push_held(42);
        batch.push_held(99);

        let mut recorded_in_exec = Vec::new();
        let mut kept_held = Vec::new();
        let ran = batch
            .flush(
                |list| -> Result<(), &'static str> {
                    events.borrow_mut().push("execute");
                    recorded_in_exec = list.borrow().clone();
                    Ok(())
                },
                |_list, held| {
                    events.borrow_mut().push("keep");
                    kept_held = held;
                },
                |post| events.borrow_mut().push(post),
            )
            .expect("coalesced flush should succeed");

        assert!(ran);
        assert_eq!(opens, 1, "all 4 steps must share one lazily opened list");
        assert_eq!(
            recorded_in_exec,
            ["object_send", "mips_send", "texture_drain", "small_and_heap_send"]
        );
        assert_eq!(kept_held, [42, 99]);
        assert_eq!(
            *events.borrow(),
            [
                "execute",
                "keep",
                "post:object_send",
                "post:mips_send",
                "post:texture_drain",
                "post:small_and_heap_send",
            ]
        );
    }

    #[test]
    fn pre_batch_fail_closed_on_execute_error() {
        let mut batch: super::PreSubmitCore<u32, u32, &'static str> = super::PreSubmitCore::default();
        let _ = batch.open_or_get(|| 7);
        batch.push_held(1);
        batch.push_post("mips:set_sent");
        batch.push_post("tex:set_sent");
        batch.push_post("tex:finish");

        let mut kept = false;
        let mut posts_run = 0usize;
        let (err, list, held, post) = batch
            .flush(
                |_| -> Result<(), &'static str> { Err("DXGI_ERROR_DEVICE_REMOVED") },
                |_, _| kept = true,
                |_| posts_run += 1,
            )
            .expect_err("execute error must propagate");

        assert_eq!(err, "DXGI_ERROR_DEVICE_REMOVED");
        assert_eq!(list, 7);
        assert_eq!(held, [1]);
        assert_eq!(post, ["mips:set_sent", "tex:set_sent", "tex:finish"]);
        assert!(!kept, "failed command list must never be pooled");
        assert_eq!(posts_run, 0, "post-execute notifications must not fire on error");
    }

    #[test]
    fn pre_batch_fail_closed_on_void_execute_then_device_removed() {
        let mut batch: super::PreSubmitCore<u32, u32, &'static str> = super::PreSubmitCore::default();
        let _ = batch.open_or_get(|| 11);
        batch.push_held(55);
        batch.push_post("mips:drained");
        batch.push_post("mips:set_sent");
        batch.push_post("tex:set_sent");

        let mut void_execute_called = false;
        let mut kept = false;
        let mut posts_run = 0usize;
        let ((err, submitted_to_queue), list, held, post) = batch
            .flush(
                |_| -> Result<(), (&'static str, bool)> {
                    // Models D3D12 `ExecuteCommandLists` returning `void`,
                    // followed by `GetDeviceRemovedReason()` returning `Err`.
                    void_execute_called = true;
                    Err(("DXGI_ERROR_DEVICE_HUNG", true))
                },
                |_, _| kept = true,
                |_| posts_run += 1,
            )
            .expect_err("device-removed reason after void ExecuteCommandLists must fail closed");

        assert!(void_execute_called);
        assert!(submitted_to_queue, "caller must know payload was handed to queue so it stays pinned");
        assert_eq!(err, "DXGI_ERROR_DEVICE_HUNG");
        assert_eq!(list, 11);
        assert_eq!(held, [55]);
        assert_eq!(post, ["mips:drained", "mips:set_sent", "tex:set_sent"]);
        assert!(!kept, "rejected list must not be pooled");
        assert_eq!(posts_run, 0, "no readiness/post notifications may fire after device removal");
    }

    #[test]
    fn pre_batch_fail_closed_on_drop_without_flush() {
        let fired = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        {
            let mut batch: super::PreSubmitCore<u32, u32, Box<dyn FnOnce()>> = super::PreSubmitCore::default();
            let _ = batch.open_or_get(|| 1);
            let f = fired.clone();
            batch.push_post(Box::new(move || {
                f.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }));
            // Dropped without calling `flush`.
        }
        assert_eq!(fired.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[test]
    fn card_before_keys_overlap_detection() {
        // Inline path (<= 8 dirty keys)
        assert!(!super::keys_overlap([].into_iter(), [(1, 2)].into_iter()));
        assert!(!super::keys_overlap([1, 2].into_iter(), [].into_iter()));
        assert!(!super::keys_overlap([1, 2].into_iter(), [(3, 4), (5, 6)].into_iter()));
        assert!(super::keys_overlap([1, 2].into_iter(), [(2, 4)].into_iter()));
        assert!(super::keys_overlap([1, 2].into_iter(), [(3, 1)].into_iter()));

        // FastSet spill path (> 8 dirty keys)
        let many: Vec<usize> = (1..=16).collect();
        assert!(!super::keys_overlap(many.iter().copied(), [(17, 18), (19, 20)].into_iter()));
        assert!(super::keys_overlap(many.iter().copied(), [(17, 16)].into_iter()));
        assert!(super::keys_overlap(many.iter().copied(), [(9, 100)].into_iter()));
    }

    #[test]
    fn pre_batch_take_for_fold_returns_none_without_list() {
        let mut batch: super::PreSubmitCore<u32, u32, &'static str> = super::PreSubmitCore::default();
        assert!(!batch.has_list());
        batch.push_post("tex:finish");
        assert!(batch.take_for_fold().is_none());
    }

    #[test]
    fn pre_batch_take_for_fold_preserves_list_held_and_fifo_post() {
        let mut batch: super::PreSubmitCore<u32, u32, &'static str> = super::PreSubmitCore::default();
        let _ = batch.open_or_get(|| 99);
        assert!(batch.has_list());
        batch.push_held(10);
        batch.push_held(20);
        batch.push_post("post:object_send");
        batch.push_post("post:mips_send");
        batch.push_post("post:texture_drain");

        let (list, held, post) = batch.take_for_fold().expect("opened batch must fold");
        assert_eq!(list, 99);
        assert_eq!(held, [10, 20]);
        assert_eq!(post, ["post:object_send", "post:mips_send", "post:texture_drain"]);
    }

    #[test]
    fn prepend_folded_list_shifts_group_ends() {
        let mut lists = vec![Some(10), Some(20), Some(30)];
        let mut ends = vec![1, 3];
        super::prepend_folded_list(&mut lists, &mut ends, 1);
        assert_eq!(lists, vec![Some(1), Some(10), Some(20), Some(30)]);
        assert_eq!(ends, vec![2, 4]);

        // Empty lists case: folded batch still executes as a 1-list submission.
        let mut empty_lists: Vec<Option<u32>> = Vec::new();
        let mut empty_ends: Vec<usize> = Vec::new();
        super::prepend_folded_list(&mut empty_lists, &mut empty_ends, 7);
        assert_eq!(empty_lists, vec![Some(7)]);
        assert!(empty_ends.is_empty());
    }
}
