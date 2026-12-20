/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#ifndef NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_REQ_H
#define NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_REQ_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/container/inlined_vector.h"

#include "backend/backend_engine.h"
#include "common/nixl_log.h"

#include "ucx_backend.h"
#include "ucx_sgl.h"
#include "ucx_utils.h"

class nixlUcxBackendReqH : public nixlBackendReqH {
public:
    std::optional<nixl::trace::TraceContext> traceContext;
    std::uint64_t traceRequestId = 0;
    std::uint64_t traceExecution = 0;

    explicit nixlUcxBackendReqH(nixlUcxWorker *worker) {
        setWorker(worker);
    }

    void
    init(const ucx_connection_ptr_t &conn, const nixlUcxEp &ep) {
        NIXL_ASSERT(requests_.empty());
        conn_ = conn;
        ep_ = &ep;
        // The previous post freed its requests, so none of their callbacks can still run
        error_.store(NIXL_SUCCESS, std::memory_order_relaxed);
        events_.store(0, std::memory_order_relaxed);
        dataReq_.store(nullptr, std::memory_order_relaxed);
        if (notif_.empty()) {
            notifStatus_.reset();
        }
    }

    [[nodiscard]] const nixlUcxEp &
    getEp() const {
        NIXL_ASSERT(ep_ != nullptr);
        return *ep_;
    }

    [[nodiscard]] nixl_status_t
    append(nixl_status_t status, nixlUcxReq req) {
        if (status == NIXL_IN_PROG) [[likely]] {
            requests_.push_back(req);
        } else if (status != NIXL_SUCCESS) {
            // Earlier requests may still use the buffers: status() reports it once they complete
            setError(status);
            return requests_.empty() ? status : NIXL_IN_PROG;
        }

        return NIXL_SUCCESS;
    }

    /**
     * @brief Flush the bound endpoint and track the flush request
     */
    [[nodiscard]] nixl_status_t
    flush() {
        nixlUcxReq req = nullptr;
        const bool has_notif = !notif_.empty();
        NIXL_ASSERT(has_notif == (notifStatus_ != nullptr));
        const bool need_cb = has_notif || (callback_ != nullptr);
        const nixlUcxReq data_req = requests_.empty() ? nullptr : requests_.front();
        dataReq_.store(data_req, std::memory_order_relaxed);
        if ((callback_ != nullptr) && (data_req == nullptr)) {
            // No data request is in progress to complete the data event
            completeEvent(data_event);
        }
        const nixl_status_t status = ep_->flushEp(req, need_cb ? flushCb : nullptr, this);
        if ((callback_ != nullptr) && (data_req != nullptr) &&
            (ucp_request_check_status(data_req) != UCS_INPROGRESS)) {
            // Its callback may have run before it was tracked. The flush took the worker lock
            // that UCX holds during callbacks, so the check observes any callback that missed it.
            completeEvent(data_event);
        }
        if (need_cb && (status == NIXL_SUCCESS)) {
            flushCb(nullptr, UCS_OK, this);
        }

        const nixl_status_t ret = append(status, req);
        if ((ret == NIXL_IN_PROG) && (callback_ != nullptr)) {
            // The flush failed to post, so the data request in progress completes the post
            completeEvent(flush_event);
        }
        return ret;
    }

    // For the data requests of a post, with this handle as user data
    [[nodiscard]] ucp_send_nbx_callback_t
    dataCb() const noexcept {
        return (callback_ != nullptr) ? dataCompleted : nullptr;
    }

    virtual void
    setNotif(std::string &&notif) {
        NIXL_ASSERT(!hasPendingRequests());
        notif_ = std::move(notif);
        notifStatus_ =
            notif_.empty() ? nullptr : std::make_shared<nixl::ucx::amSendStatus>(NIXL_IN_PROG);
    }

    // The callback is not owned and must stay valid until the request is released
    virtual void
    setCallback(nixlBackendReqCallback *callback) {
        callback_ = callback;
    }

    [[nodiscard]] virtual bool
    isComposite() const noexcept {
        return false;
    }

#ifdef HAVE_UCX_SGL_API
    [[nodiscard]] virtual std::optional<nixl::ucx::sglXfer> &
    getSgl() noexcept {
        return sgl_;
    }
#endif

    virtual void
    release() {
        size_t incomplete_reqs = 0;
        for (nixlUcxReq req : requests_) {
            incomplete_reqs += releaseRequest(req);
        }
        if (incomplete_reqs != 0) {
            NIXL_WARN << "request handle " << this << " released with " << incomplete_reqs
                      << " requests in progress";
        }
        reset();
    }

    [[nodiscard]] virtual nixl_status_t
    status() {
        if (requests_.empty()) {
            /* No pending transmissions */
            if (notifStatus_ && (notifStatus_->load(std::memory_order_relaxed) == NIXL_IN_PROG)) {
                worker_->progressLoop();
            }
            return terminalStatus();
        }

        worker_->progressLoop();

        /* If last request is incomplete, return NIXL_IN_PROG early without
         * checking other requests */
        if (ucp_request_check_status(requests_.back()) == UCS_INPROGRESS) {
            return NIXL_IN_PROG;
        }

        /* A failed request does not stop the others, which may still use the
         * buffers. Report a failure only once all of them have completed. */
        size_t incomplete_reqs = 0;
        for (nixlUcxReq req : requests_) {
            const nixl_status_t ret = nixl::ucx::ucsToNixlStatus(ucp_request_check_status(req));
            if (ret == NIXL_IN_PROG) {
                requests_[incomplete_reqs++] = req;
                continue;
            }

            if (ret != NIXL_SUCCESS) {
                setError(ret);
            }
            worker_->reqRelease(req);
        }

        requests_.resize(incomplete_reqs);
        return (incomplete_reqs != 0) ? NIXL_IN_PROG : terminalStatus();
    }

    [[nodiscard]] bool
    hasPendingRequests() const noexcept {
        return !requests_.empty();
    }

    [[nodiscard]] nixlUcxWorker *
    getWorker() const noexcept {
        return worker_;
    }

    [[nodiscard]] size_t
    getWorkerId() const noexcept {
        return worker_->getId();
    }

protected:
    void
    setWorker(nixlUcxWorker *worker) {
        NIXL_ASSERT(worker_ == nullptr || worker == nullptr);
        worker_ = worker;
    }

    nixl_status_t
    sendNotif() {
        NIXL_ASSERT(!notif_.empty());
        const nixl_status_t status = getEp().sendAm(nixl::ucx::am_cb_op_t::NOTIF_STR,
                                                    std::exchange(notif_, {}),
                                                    UCP_AM_SEND_FLAG_EAGER,
                                                    notifStatus_,
                                                    callback_);
        if (status != NIXL_IN_PROG) {
            notifStatus_->store(status);
        }
        return status;
    }

private:
    // A post to a single endpoint issues at most two requests:
    // one data request and one flush request.
    static constexpr size_t max_requests = 2;

    // With a request callback, the data request and the flush each set their bit when they
    // complete, on any thread, and the one that sets the second bit completes the post
    static constexpr uint8_t data_event = 1;
    static constexpr uint8_t flush_event = 2;

    static void
    flushCb(void *, ucs_status_t status, void *user_data) {
        const auto handle = static_cast<nixlUcxBackendReqH *>(user_data);
        if (status != UCS_OK) {
            handle->setError(nixl::ucx::ucsToNixlStatus(status));
        }
        if (handle->callback_ != nullptr) {
            handle->completeEvent(flush_event);
        } else if ((status == UCS_OK) && !handle->notif_.empty() && !handle->dataFailed()) {
            // status() reports the send result from notifStatus_
            (void)handle->sendNotif();
        }
    }

    static void
    dataCompleted(void *request, ucs_status_t status, void *user_data) {
        const auto handle = static_cast<nixlUcxBackendReqH *>(user_data);
        if (status != UCS_OK) {
            handle->setError(nixl::ucx::ucsToNixlStatus(status));
        }
        // Earlier requests of the post can complete as well, so only the tracked one counts
        if (request == handle->dataReq_.load(std::memory_order_relaxed)) {
            handle->completeEvent(data_event);
        }
    }

    void
    completeEvent(uint8_t event) {
        const uint8_t prev = events_.fetch_or(event, std::memory_order_acq_rel);
        if ((prev | event) != (data_event | flush_event) || (prev & event)) {
            return;
        }

        nixl_status_t result = error_.load(std::memory_order_acquire);
        if (result != NIXL_SUCCESS) {
            result = checkConnection(result);
        } else if (!notif_.empty()) {
            result = sendNotif();
            if (result == NIXL_IN_PROG) {
                // The send callback calls the request callback
                return;
            }
        }
        callback_->completed(result);
    }

    // After a successful flush, the data request posted before it has its final status
    [[nodiscard]] bool
    dataFailed() const noexcept {
        const nixlUcxReq data_req = dataReq_.load(std::memory_order_relaxed);
        return (data_req != nullptr) && UCS_STATUS_IS_ERR(ucp_request_check_status(data_req));
    }

    void
    setError(nixl_status_t status) noexcept {
        nixl_status_t expected = NIXL_SUCCESS;
        error_.compare_exchange_strong(expected, status, std::memory_order_acq_rel);
    }

    [[nodiscard]] nixl_status_t
    terminalStatus() {
        const nixl_status_t error = error_.load(std::memory_order_acquire);
        return (error != NIXL_SUCCESS) ? checkConnection(error) : notifStatus();
    }

    [[nodiscard]] nixl_status_t
    notifStatus() {
        if (!notifStatus_) {
            return NIXL_SUCCESS;
        }

        const nixl_status_t status = notifStatus_->load(std::memory_order_acquire);
        if ((status == NIXL_SUCCESS) || (status == NIXL_IN_PROG)) {
            return status;
        }

        return checkConnection(status);
    }

    [[nodiscard]] bool
    releaseRequest(nixlUcxReq req) {
        const bool incomplete =
            nixl::ucx::ucsToNixlStatus(ucp_request_check_status(req)) == NIXL_IN_PROG;
        if (incomplete) {
            // TODO: Need process this properly.
            // it may not be enough to cancel UCX request
            worker_->reqCancel(req);
        }
        worker_->reqRelease(req);
        return incomplete;
    }

    void
    reset() noexcept {
        requests_.clear();
        notifStatus_.reset();
        notif_.clear();
        conn_.reset();
        ep_ = nullptr;
    }

    [[nodiscard]] nixl_status_t
    checkConnection(const nixl_status_t status = NIXL_SUCCESS) const {
        NIXL_ASSERT(ep_ != nullptr);
        const nixl_status_t conn_status = ep_->checkTxState();
        return (conn_status != NIXL_SUCCESS) ? conn_status : status;
    }

#ifdef HAVE_UCX_SGL_API
    std::optional<nixl::ucx::sglXfer> sgl_;
#endif

    // Keeps the connection (which owns the endpoint) alive for the lifetime
    // of the request handle.
    ucx_connection_ptr_t conn_;
    // Resolved endpoint over which data and notifications are sent.
    const nixlUcxEp *ep_ = nullptr;
    absl::InlinedVector<nixlUcxReq, max_requests> requests_;
    // Tracked data request, null if none, which the data and flush callbacks read. It is freed
    // only after the flush completes, under the worker lock that UCX holds during callbacks.
    std::atomic<nixlUcxReq> dataReq_ = nullptr;
    // First error of this post, set concurrently by UCX callbacks and the posting thread
    std::atomic<nixl_status_t> error_ = NIXL_SUCCESS;
    // data_event and flush_event bits of this post, with a request callback
    std::atomic<uint8_t> events_ = 0;
    nixlUcxWorker *worker_ = nullptr;
    std::string notif_;
    // Status of the notification send, shared with that send; null without a notification.
    std::shared_ptr<nixl::ucx::amSendStatus> notifStatus_;
    nixlBackendReqCallback *callback_ = nullptr;
};

#endif // NIXL_SRC_PLUGINS_UCX_UCX_BACKEND_REQ_H
