/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "common.h"
#include "common/hw_info.h"
#include "nixl.h"
#include "nixl_monitor.h"
#include "transfer_request.h"
#include "ucx_backend.h"
#include "ucx_backend_req.h"
#include "ucx_utils.h"

#include <gtest/gtest.h>
#include <poll.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

namespace {

// How long a transfer must stay in progress while a peer holds back its data
constexpr std::chrono::milliseconds hold_time(200);

const auto sgl_values =
#ifdef HAVE_UCX_SGL_API
    testing::Bool();
#else
    testing::Values(false);
#endif

/**
 * A chunk of a thread pool transfer fails to post, while the target holds back
 * the read of another chunk: the transfer completes only once that read does.
 */
class UcxFailedChunk : public testing::TestWithParam<std::tuple<bool, bool>> {};

TEST_P(UcxFailedChunk, TransferWaitsForChunkInProgress) {
    const auto [use_monitor, use_sgl] = GetParam();
    gtest::ScopedEnv env;
    env.addVar("UCX_TLS", "tcp,cuda_copy");
    env.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
    env.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", use_sgl ? "y" : "n");
    const gtest::LogIgnoreGuard ib_warning(
        "IB device\\(s\\) were detected, but accelerated IB support was not found");
    const gtest::LogIgnoreGuard efa_warning(
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");
    const gtest::LogIgnoreGuard mock_plugin_probe(
        "Plugin file does not exist: .*/test/gtest/mocks/libplugin_UCX.so");

    // Declared before the agents, which stop UCX: a failed test can leave the read in progress
    constexpr size_t chunk_size = 4096;
    const std::vector<char> source(2 * chunk_size, 'x');
    std::vector<char> destination(2 * chunk_size, 0);
    std::optional<nixlCompletionMonitor> monitor;
    nixlAgentConfig target_cfg;
    target_cfg.useProgThread = false;
    target_cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    // A completion monitor needs the progress thread of the initiator
    nixlAgentConfig initiator_cfg = target_cfg;
    initiator_cfg.useProgThread = use_monitor;
    nixlAgent target("chunk_target", target_cfg);
    nixlAgent initiator("chunk_initiator", initiator_cfg);
    nixlBackendH *backend = nullptr;
    ASSERT_EQ(target.createBackend("UCX", {}, backend), NIXL_SUCCESS);
    // One shared worker, then two dedicated workers with a chunk of one descriptor each
    constexpr size_t num_workers = 3;
    const nixl_b_params_t params{{"num_workers", std::to_string(num_workers)},
                                 {"num_threads", std::to_string(num_workers - 1)},
                                 {"split_batch_size", "0"}};
    ASSERT_EQ(initiator.createBackend("UCX", params, backend), NIXL_SUCCESS);

    const auto source_addr = reinterpret_cast<uintptr_t>(source.data());
    const auto destination_addr = reinterpret_cast<uintptr_t>(destination.data());
    nixl_reg_dlist_t source_regs(DRAM_SEG);
    nixl_reg_dlist_t destination_regs(DRAM_SEG);
    source_regs.addDesc(nixlBlobDesc(source_addr, source.size(), 0));
    destination_regs.addDesc(nixlBlobDesc(destination_addr, destination.size(), 0));
    ASSERT_EQ(target.registerMem(source_regs), NIXL_SUCCESS);
    ASSERT_EQ(initiator.registerMem(destination_regs), NIXL_SUCCESS);
    std::string metadata;
    std::string target_name;
    ASSERT_EQ(target.getLocalMD(metadata), NIXL_SUCCESS);
    ASSERT_EQ(initiator.loadRemoteMD(metadata, target_name), NIXL_SUCCESS);

    nixl_xfer_dlist_t local(DRAM_SEG);
    nixl_xfer_dlist_t remote(DRAM_SEG);
    for (size_t i = 0; i < 2; ++i) {
        local.addDesc(nixlBasicDesc(destination_addr + i * chunk_size, chunk_size, 0));
        remote.addDesc(nixlBasicDesc(source_addr + i * chunk_size, chunk_size, 0));
    }

    // The endpoint of the second chunk fails, so that chunk fails to post
    nixlDlistH *remote_side = nullptr;
    ASSERT_EQ(initiator.prepXferDlist(target_name, remote, remote_side), NIXL_SUCCESS);
    const auto &remote_descs = *remote_side->descs.begin()->second;
    const auto *remote_md = static_cast<const nixlUcxPublicMetadata *>(remote_descs[0].metadataP);
    const auto &failed_ep = remote_md->conn->getEp(num_workers - 1);
    failed_ep->err_cb(failed_ep->getEp(), UCS_ERR_CONNECTION_RESET);
    ASSERT_EQ(initiator.releasedDlistH(remote_side), NIXL_SUCCESS);

    nixlXferReqH *request = nullptr;
    ASSERT_EQ(initiator.createXferReq(NIXL_READ, local, remote, target_name, request),
              NIXL_SUCCESS);
    nixl_opt_args_t extra;
    if (use_monitor) {
        extra.monitor = &monitor.emplace(initiator);
    }
    ASSERT_EQ(initiator.postXferReq(request, &extra), NIXL_IN_PROG);

    std::vector<nixlXferCompletion> completions;
    if (use_monitor) {
        EXPECT_EQ(monitor->waitAll(completions, hold_time), NIXL_IN_PROG);
        EXPECT_TRUE(completions.empty());
    } else {
        const auto hold_end = std::chrono::steady_clock::now() + hold_time;
        while (std::chrono::steady_clock::now() < hold_end) {
            ASSERT_EQ(initiator.getXferStatus(request), NIXL_IN_PROG);
        }
    }

    nixl_notifs_t notifs;
    nixl_status_t status = NIXL_IN_PROG;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
        EXPECT_EQ(target.getNotifs(notifs), NIXL_SUCCESS);
        if (!use_monitor) {
            status = initiator.getXferStatus(request);
        } else if (monitor->waitAll(completions, std::chrono::milliseconds(1)) == NIXL_SUCCESS) {
            ASSERT_EQ(completions.size(), 1u);
            status = completions.front().status;
        }
    }
    // Checking, releasing and deregistering are safe only once the transfer is done
    ASSERT_NE(status, NIXL_IN_PROG);
    EXPECT_EQ(status, NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_TRUE(std::equal(source.begin(), source.begin() + chunk_size, destination.begin()));
    if (use_monitor) {
        // The monitor returned the request once
        EXPECT_EQ(monitor->waitAll(completions, std::chrono::milliseconds(0)), NIXL_SUCCESS);
        EXPECT_TRUE(completions.empty());
    }

    EXPECT_EQ(initiator.releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(initiator.deregisterMem(destination_regs), NIXL_SUCCESS);
    EXPECT_EQ(target.deregisterMem(source_regs), NIXL_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(PollAndMonitor,
                         UcxFailedChunk,
                         testing::Combine(testing::Bool(), sgl_values),
                         [](const auto &info) {
                             return std::string(std::get<0>(info.param) ? "Monitor" : "Poll") +
                                 (std::get<1>(info.param) ? "Sgl" : "Contig");
                         });

/**
 * The last descriptor of a transfer completes at once, while the target holds back the
 * read of the one before it: the transfer completes, once, only after that read.
 */
class UcxImmediateLastDescriptor : public testing::TestWithParam<bool> {};

TEST_P(UcxImmediateLastDescriptor, TransferWaitsForEarlierRead) {
    const bool use_monitor = GetParam();
    gtest::ScopedEnv env;
    env.addVar("UCX_TLS", "tcp,cuda_copy");
    env.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
    env.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "n");
    const gtest::LogIgnoreGuard ib_warning(
        "IB device\\(s\\) were detected, but accelerated IB support was not found");
    const gtest::LogIgnoreGuard efa_warning(
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured");
    const gtest::LogIgnoreGuard mock_plugin_probe(
        "Plugin file does not exist: .*/test/gtest/mocks/libplugin_UCX.so");
    const gtest::LogIgnoreGuard zero_length("addDesc: zero-length descriptor detected");

    // Declared before the agents, which stop UCX: a failed test can leave the read in progress
    constexpr size_t size = 4096;
    const std::vector<char> source(size, 'x');
    std::vector<char> destination(size, 0);
    std::optional<nixlCompletionMonitor> monitor;
    nixlAgentConfig target_cfg;
    target_cfg.useProgThread = false;
    target_cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    nixlAgentConfig initiator_cfg = target_cfg;
    initiator_cfg.useProgThread = use_monitor;
    nixlAgent target("immediate_target", target_cfg);
    nixlAgent initiator("immediate_initiator", initiator_cfg);
    nixlBackendH *backend = nullptr;
    ASSERT_EQ(target.createBackend("UCX", {}, backend), NIXL_SUCCESS);
    ASSERT_EQ(initiator.createBackend("UCX", {}, backend), NIXL_SUCCESS);

    const auto source_addr = reinterpret_cast<uintptr_t>(source.data());
    const auto destination_addr = reinterpret_cast<uintptr_t>(destination.data());
    nixl_reg_dlist_t source_regs(DRAM_SEG);
    nixl_reg_dlist_t destination_regs(DRAM_SEG);
    source_regs.addDesc(nixlBlobDesc(source_addr, size, 0));
    destination_regs.addDesc(nixlBlobDesc(destination_addr, size, 0));
    ASSERT_EQ(target.registerMem(source_regs), NIXL_SUCCESS);
    ASSERT_EQ(initiator.registerMem(destination_regs), NIXL_SUCCESS);
    std::string metadata;
    std::string target_name;
    ASSERT_EQ(target.getLocalMD(metadata), NIXL_SUCCESS);
    ASSERT_EQ(initiator.loadRemoteMD(metadata, target_name), NIXL_SUCCESS);

    nixl_xfer_dlist_t local(DRAM_SEG);
    nixl_xfer_dlist_t remote(DRAM_SEG);
    local.addDesc(nixlBasicDesc(destination_addr, size, 0));
    remote.addDesc(nixlBasicDesc(source_addr, size, 0));
    // UCX completes a read of zero length at once
    local.addDesc(nixlBasicDesc(destination_addr, 0, 0));
    remote.addDesc(nixlBasicDesc(source_addr, 0, 0));
    nixl_opt_args_t extra;
    extra.notifMsg = "notification";
    extra.hasNotif = true;
    nixlXferReqH *request = nullptr;
    ASSERT_EQ(initiator.createXferReq(NIXL_READ, local, remote, target_name, request, &extra),
              NIXL_SUCCESS);
    if (use_monitor) {
        extra.monitor = &monitor.emplace(initiator);
    }
    ASSERT_EQ(initiator.postXferReq(request, &extra), NIXL_IN_PROG);

    const auto hold_end = std::chrono::steady_clock::now() + hold_time;
    while (std::chrono::steady_clock::now() < hold_end) {
        ASSERT_EQ(initiator.getXferStatus(request), NIXL_IN_PROG);
    }

    nixl_notifs_t notifs;
    nixl_status_t status = NIXL_IN_PROG;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((status == NIXL_IN_PROG) && (std::chrono::steady_clock::now() < deadline)) {
        EXPECT_EQ(target.getNotifs(notifs), NIXL_SUCCESS);
        status = initiator.getXferStatus(request);
    }
    ASSERT_EQ(status, NIXL_SUCCESS);
    EXPECT_EQ(source, destination);
    if (use_monitor) {
        // The callback signals the monitor before the notification send reports completion
        pollfd pfd = {monitor->fd(), POLLIN, 0};
        EXPECT_EQ(poll(&pfd, 1, 0), 1);
        std::vector<nixlXferCompletion> completions;
        EXPECT_EQ(monitor->waitAll(completions, std::chrono::milliseconds(0)), NIXL_SUCCESS);
        EXPECT_EQ(completions.size(), 1u);
    }
    while (notifs.empty() && (std::chrono::steady_clock::now() < deadline)) {
        EXPECT_EQ(target.getNotifs(notifs), NIXL_SUCCESS);
    }
    ASSERT_EQ(notifs.size(), 1u);
    EXPECT_EQ(notifs.begin()->second, std::vector<nixl_blob_t>{"notification"});

    EXPECT_EQ(initiator.releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(initiator.deregisterMem(destination_regs), NIXL_SUCCESS);
    EXPECT_EQ(target.deregisterMem(source_regs), NIXL_SUCCESS);
}

INSTANTIATE_TEST_SUITE_P(PollAndMonitor,
                         UcxImmediateLastDescriptor,
                         testing::Bool(),
                         [](const auto &info) { return info.param ? "Monitor" : "Poll"; });

// The workers progress only on the test thread, which therefore also runs the callback
struct CompletionCounter : nixlBackendReqCallback {
    void
    completed(nixl_status_t result) override {
        status = result;
        ++calls;
    }

    size_t calls = 0;
    nixl_status_t status = NIXL_IN_PROG;
};

/**
 * A transfer whose read and flush go to two peers: one holds back its progress,
 * and the other fails. Over TCP, a read waits for the progress of the peer with
 * the data, and a flush after a send waits for the peer as well.
 */
class UcxHeldRequest : public testing::TestWithParam<bool> {
protected:
    static constexpr size_t size = 4096;

    void
    SetUp() override {
        // On a host with NVIDIA GPUs, NIXL rejects transports without CUDA support
        env_.addVar("UCX_TLS",
                    (nixl::hwInfo::instance().numNvidiaGpus == 0) ? "tcp" : "tcp,cuda_copy");
        context_ = std::make_unique<nixlUcxContext>(
            std::vector<std::string>{}, false, 3, nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE, 0);
        sender_ = std::make_unique<nixlUcxWorker>(*context_);
        holder_ = std::make_unique<nixlUcxWorker>(*context_);
        dropper_ = std::make_unique<nixlUcxWorker>(*context_);
        ASSERT_EQ(UCS_OK,
                  holder_->regAmCallback(
                      nixl::ucx::am_cb_op_t::NOTIF_STR, countNotification, &notifications_));
        ASSERT_EQ(UCS_OK,
                  dropper_->regAmCallback(nixl::ucx::am_cb_op_t::NOTIF_STR, ignore, nullptr));
        auto holder_address = holder_->epAddr();
        holderEp_ = sender_->connect(holder_address.data());
        auto dropper_address = dropper_->epAddr();
        dropperEp_ = sender_->connect(dropper_address.data());
        ASSERT_NE(nullptr, holderEp_);
        ASSERT_NE(nullptr, dropperEp_);

        ASSERT_EQ(0, context_->memReg(source_.data(), size, sourceMem_, DRAM_SEG));
        ASSERT_EQ(0, context_->memReg(destination_.data(), size, destinationMem_, DRAM_SEG));
        const std::string packed_rkey = context_->packRkey(sourceMem_);
        rkey_ = std::make_unique<nixl::ucx::rkey>(*holderEp_, packed_rkey.data());
        dropperRkey_ = std::make_unique<nixl::ucx::rkey>(*dropperEp_, packed_rkey.data());
        ASSERT_NO_FATAL_FAILURE(syncPeer(*holderEp_));
        ASSERT_NO_FATAL_FAILURE(syncPeer(*dropperEp_));
    }

    // In the order UCX requires, also when a failed test leaves the read in progress
    void
    TearDown() override {
        transfer_.reset();
        holderEp_.reset();
        dropperEp_.reset();
        rkey_.reset();
        dropperRkey_.reset();
        sender_.reset();
        holder_.reset();
        dropper_.reset();
        for (nixlUcxMem *mem : {&sourceMem_, &destinationMem_}) {
            if (mem->getMemh() != nullptr) {
                context_->memDereg(*mem);
            }
        }
    }

    [[nodiscard]] bool
    useCallback() const {
        return GetParam();
    }

    template<typename Predicate>
    bool
    waitUntil(Predicate predicate) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        do {
            if (predicate()) {
                return true;
            }
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    // An unacknowledged send keeps the next flush to the dropper, or to the holder, in progress
    void
    sendToDropper() {
        holdNextFlush(*dropperEp_);
    }

    void
    sendToHolder() {
        holdNextFlush(*holderEp_);
    }

    void
    dropPeer() {
        dropper_.reset();
        ASSERT_TRUE(waitUntil([&] {
            sender_->progress();
            return dropperEp_->checkTxState() != NIXL_SUCCESS;
        }));
    }

    void
    waitForFailedRead() {
        ASSERT_TRUE(waitUntil([&] {
            sender_->progress();
            return ucp_request_check_status(read_) != UCS_INPROGRESS;
        }));
        EXPECT_TRUE(UCS_STATUS_IS_ERR(ucp_request_check_status(read_)));
    }

    // Runs the callback of the read, which the transfer tracks but has not flushed yet
    void
    completeRead() {
        ASSERT_TRUE(waitUntil([&] {
            progressAll();
            return ucp_request_check_status(read_) != UCS_INPROGRESS;
        }));
        EXPECT_EQ(UCS_OK, ucp_request_check_status(read_));
    }

    // Starts the transfer with a read that the named peer holds, bound to the other peer
    void
    startHolderRead() {
        startRead(*holderEp_, *rkey_, *dropperEp_);
    }

    // As startHolderRead(), after an earlier read of the transfer that completed before the
    // next one was posted, which frees it as the engine does
    void
    startHolderReadAfterCompletedRead() {
        beginTransfer(*dropperEp_);
        nixlUcxReq req = nullptr;
        ASSERT_NO_FATAL_FAILURE(postRead(*dropperEp_, *dropperRkey_, req));
        const std::unique_ptr<void, decltype(&ucp_request_free)> earlier(req, ucp_request_free);
        ASSERT_TRUE(waitUntil([&] {
            progressAll();
            return ucp_request_check_status(req) != UCS_INPROGRESS;
        }));
        ASSERT_NO_FATAL_FAILURE(postRead(*holderEp_, *rkey_, read_));
        ASSERT_EQ(NIXL_SUCCESS, transfer_->append(NIXL_IN_PROG, read_));
    }

    void
    startDropperRead() {
        startRead(*dropperEp_, *dropperRkey_, *holderEp_);
    }

    void
    expectHeld() {
        const auto hold_end = std::chrono::steady_clock::now() + hold_time;
        while (std::chrono::steady_clock::now() < hold_end) {
            ASSERT_EQ(NIXL_IN_PROG, transfer_->status());
        }
        EXPECT_EQ(0u, callback_.calls);
    }

    void
    expectFailedOnceReadCompletes() {
        ASSERT_NO_FATAL_FAILURE(expectFailedOnceHolderProgresses());
        EXPECT_EQ(source_, destination_);
    }

    void
    expectFailedOnceHolderProgresses() {
        nixl_status_t status = NIXL_IN_PROG;
        ASSERT_TRUE(waitUntil([&] {
            holder_->progress();
            return (status = transfer_->status()) != NIXL_IN_PROG;
        }));
        EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, status);
        EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, transfer_->status());
        if (useCallback()) {
            EXPECT_EQ(1u, callback_.calls);
            EXPECT_EQ(NIXL_ERR_REMOTE_DISCONNECT, callback_.status);
        }
    }

    void
    expectSucceeded() {
        nixl_status_t status = NIXL_IN_PROG;
        ASSERT_TRUE(waitUntil([&] {
            progressAll();
            return (status = transfer_->status()) != NIXL_IN_PROG;
        }));
        EXPECT_EQ(NIXL_SUCCESS, status);
        EXPECT_EQ(source_, destination_);
        if (useCallback()) {
            EXPECT_EQ(1u, callback_.calls);
            EXPECT_EQ(NIXL_SUCCESS, callback_.status);
        }
    }

    // Everything sent to the holder has arrived, and none of it was the notification
    void
    expectNoNotification() {
        ASSERT_NO_FATAL_FAILURE(syncPeer(*holderEp_));
        EXPECT_EQ(0u, notifications_);
    }

    [[nodiscard]] nixlUcxBackendReqH &
    transfer() noexcept {
        return *transfer_;
    }

private:
    // Releases a transfer and then destroys it, as the engine does
    struct transferDeleter {
        void
        operator()(nixlUcxBackendReqH *transfer) const {
            transfer->release();
            delete transfer;
        }
    };

    static constexpr std::string_view notification = "notification";

    static ucs_status_t
    ignore(void *, const void *, size_t, void *, size_t, const ucp_am_recv_param_t *) {
        return UCS_OK;
    }

    static ucs_status_t
    countNotification(void *count,
                      const void *,
                      size_t,
                      void *data,
                      size_t length,
                      const ucp_am_recv_param_t *) {
        if (std::string_view(static_cast<const char *>(data), length) == notification) {
            ++*static_cast<size_t *>(count);
        }
        return UCS_OK;
    }

    void
    holdNextFlush(nixlUcxEp &ep) {
        const nixl_status_t status =
            ep.sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR, "held", UCP_AM_SEND_FLAG_EAGER);
        ASSERT_TRUE((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG));
    }

    void
    beginTransfer(const nixlUcxEp &bound_ep) {
        transfer_.reset(new nixlUcxBackendReqH(sender_.get()));
        transfer_->setNotif(std::string(notification));
        transfer_->init({}, bound_ep);
        if (useCallback()) {
            transfer_->setCallback(&callback_);
        }
    }

    void
    postRead(nixlUcxEp &data_ep, const nixl::ucx::rkey &rkey, nixlUcxReq &req) {
        const nixl_status_t status = data_ep.read(reinterpret_cast<uint64_t>(source_.data()),
                                                  rkey,
                                                  destination_.data(),
                                                  destinationMem_,
                                                  size,
                                                  req,
                                                  transfer_->dataCb(),
                                                  transfer_.get());
        ASSERT_EQ(NIXL_IN_PROG, status);
    }

    void
    startRead(nixlUcxEp &data_ep, const nixl::ucx::rkey &rkey, const nixlUcxEp &bound_ep) {
        beginTransfer(bound_ep);
        ASSERT_NO_FATAL_FAILURE(postRead(data_ep, rkey, read_));
        ASSERT_EQ(NIXL_SUCCESS, transfer_->append(NIXL_IN_PROG, read_));
    }

    void
    progressAll() {
        sender_->progress();
        holder_->progress();
        if (dropper_) {
            dropper_->progress();
        }
    }

    // Sends and flushes while all workers progress, so the peer has received everything sent
    // before. The first call connects the endpoint. Without the send, the flush would not wait.
    void
    syncPeer(nixlUcxEp &ep) {
        const nixl_status_t sent =
            ep.sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR, "connect", UCP_AM_SEND_FLAG_EAGER);
        ASSERT_TRUE((sent == NIXL_SUCCESS) || (sent == NIXL_IN_PROG));
        nixlUcxReq req = nullptr;
        const nixl_status_t flushed = ep.flushEp(req);
        ASSERT_TRUE((flushed == NIXL_SUCCESS) || (flushed == NIXL_IN_PROG));
        if (flushed == NIXL_IN_PROG) {
            const std::unique_ptr<void, decltype(&ucp_request_free)> flush(req, ucp_request_free);
            ASSERT_TRUE(waitUntil([&] {
                progressAll();
                return ucp_request_check_status(req) != UCS_INPROGRESS;
            }));
            EXPECT_EQ(UCS_OK, ucp_request_check_status(req));
        }
    }

    gtest::ScopedEnv env_;
    std::vector<char> source_ = std::vector<char>(size, 'r');
    std::vector<char> destination_ = std::vector<char>(size, 0);
    std::unique_ptr<nixlUcxContext> context_;
    std::unique_ptr<nixlUcxWorker> sender_;
    std::unique_ptr<nixlUcxWorker> holder_;
    std::unique_ptr<nixlUcxWorker> dropper_;
    std::unique_ptr<nixlUcxEp> holderEp_;
    std::unique_ptr<nixlUcxEp> dropperEp_;
    nixlUcxMem sourceMem_;
    nixlUcxMem destinationMem_;
    std::unique_ptr<nixl::ucx::rkey> rkey_;
    std::unique_ptr<nixl::ucx::rkey> dropperRkey_;
    CompletionCounter callback_;
    size_t notifications_ = 0;
    // The read of the transfer, valid until the transfer completes
    nixlUcxReq read_ = nullptr;
    std::unique_ptr<nixlUcxBackendReqH, transferDeleter> transfer_;
};

TEST_P(UcxHeldRequest, FailedFlushWaitsForRead) {
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed with status");
    ASSERT_NO_FATAL_FAILURE(sendToDropper());
    ASSERT_NO_FATAL_FAILURE(startHolderRead());
    ASSERT_EQ(NIXL_SUCCESS, transfer().flush());
    // The flush fails with the dropper, while the holder keeps the read in progress
    ASSERT_NO_FATAL_FAILURE(dropPeer());
    ASSERT_NO_FATAL_FAILURE(expectHeld());
    ASSERT_NO_FATAL_FAILURE(expectFailedOnceReadCompletes());
}

TEST_P(UcxHeldRequest, FlushToFailedPeerWaitsForRead) {
    ASSERT_NO_FATAL_FAILURE(dropPeer());
    ASSERT_NO_FATAL_FAILURE(startHolderRead());
    // The flush to the failed endpoint fails at once (NIXL_IN_PROG) or after its post
    const nixl_status_t flushed = transfer().flush();
    ASSERT_TRUE((flushed == NIXL_IN_PROG) || (flushed == NIXL_SUCCESS));
    ASSERT_NO_FATAL_FAILURE(expectHeld());
    ASSERT_NO_FATAL_FAILURE(expectFailedOnceReadCompletes());
}

TEST_P(UcxHeldRequest, FailedReadWaitsForFlushWithoutNotification) {
    ASSERT_NO_FATAL_FAILURE(sendToHolder());
    ASSERT_NO_FATAL_FAILURE(startDropperRead());
    ASSERT_EQ(NIXL_SUCCESS, transfer().flush());
    // The read fails before the flush completes, as it would on one endpoint
    ASSERT_NO_FATAL_FAILURE(dropPeer());
    ASSERT_NO_FATAL_FAILURE(waitForFailedRead());
    ASSERT_NO_FATAL_FAILURE(expectHeld());
    ASSERT_NO_FATAL_FAILURE(expectFailedOnceHolderProgresses());
    ASSERT_NO_FATAL_FAILURE(expectNoNotification());
}

TEST_P(UcxHeldRequest, EarlierReadDoesNotCompleteTransfer) {
    const gtest::LogIgnoreGuard send_failed("UCX AM send failed with status");
    ASSERT_NO_FATAL_FAILURE(startHolderReadAfterCompletedRead());
    ASSERT_NO_FATAL_FAILURE(sendToDropper());
    ASSERT_EQ(NIXL_SUCCESS, transfer().flush());
    // The flush fails with the dropper, while the holder keeps the tracked read in progress
    ASSERT_NO_FATAL_FAILURE(dropPeer());
    ASSERT_NO_FATAL_FAILURE(expectHeld());
    ASSERT_NO_FATAL_FAILURE(expectFailedOnceReadCompletes());
}

TEST_P(UcxHeldRequest, ReadCompletedBeforeFlushCompletesTransfer) {
    ASSERT_NO_FATAL_FAILURE(startHolderRead());
    // The read completes, and its callback runs, before the flush
    ASSERT_NO_FATAL_FAILURE(completeRead());
    ASSERT_EQ(NIXL_SUCCESS, transfer().flush());
    ASSERT_NO_FATAL_FAILURE(expectSucceeded());
}

INSTANTIATE_TEST_SUITE_P(PollAndCallback, UcxHeldRequest, testing::Bool(), [](const auto &info) {
    return std::string(info.param ? "Callback" : "Poll");
});

} // namespace
