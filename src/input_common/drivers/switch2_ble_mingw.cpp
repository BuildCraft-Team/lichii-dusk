// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// MinGW/Clang WinRT COM ABI implementation of Switch 2 Pro Controller over Bluetooth LE.
// Matches the behavior and connection sequence of switch2_ble.cpp (C++/WinRT) without requiring
// MSVC's C++/WinRT projection headers.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <SDL3/SDL.h>

#include <windows.h>
#include <asyncinfo.h>
#include <eventtoken.h>
#include <objidlbase.h>
#include <roapi.h>
#include <robuffer.h>
#include <windows.devices.bluetooth.advertisement.h>
#include <windows.devices.bluetooth.genericattributeprofile.h>
#include <windows.devices.bluetooth.h>
#include <windows.foundation.collections.h>
#include <windows.foundation.h>
#include <windows.foundation.metadata.h>
#include <windows.storage.streams.h>
#include <winstring.h>

#include "common/logging.h"
#include "common/thread.h"
#include "input_common/drivers/switch2_ble.h"
#include "input_common/helpers/switch2_protocol.h"

namespace InputCommon {

namespace {

using ABI::Windows::Devices::Bluetooth::BluetoothCacheMode;
using ABI::Windows::Devices::Bluetooth::BluetoothCacheMode_Uncached;
using ABI::Windows::Devices::Bluetooth::BluetoothConnectionStatus;
using ABI::Windows::Devices::Bluetooth::BluetoothConnectionStatus_Disconnected;
using ABI::Windows::Devices::Bluetooth::BluetoothLEDevice;
using ABI::Windows::Devices::Bluetooth::IBluetoothAdapter;
using ABI::Windows::Devices::Bluetooth::IBluetoothAdapterStatics;
using ABI::Windows::Devices::Bluetooth::IBluetoothDeviceId;
using ABI::Windows::Devices::Bluetooth::IBluetoothLEDevice;
using ABI::Windows::Devices::Bluetooth::IBluetoothLEDeviceStatics;
using ABI::Windows::Devices::Bluetooth::Advertisement::BluetoothLEAdvertisementReceivedEventArgs;
using ABI::Windows::Devices::Bluetooth::Advertisement::BluetoothLEAdvertisementWatcher;
using ABI::Windows::Devices::Bluetooth::Advertisement::BluetoothLEAdvertisementWatcherStatus;
using ABI::Windows::Devices::Bluetooth::Advertisement::BluetoothLEAdvertisementWatcherStatus_Aborted;
using ABI::Windows::Devices::Bluetooth::Advertisement::BluetoothLEAdvertisementWatcherStatus_Stopped;
using ABI::Windows::Devices::Bluetooth::Advertisement::BluetoothLEManufacturerData;
using ABI::Windows::Devices::Bluetooth::Advertisement::BluetoothLEScanningMode_Active;
using ABI::Windows::Devices::Bluetooth::Advertisement::IBluetoothLEAdvertisement;
using ABI::Windows::Devices::Bluetooth::Advertisement::IBluetoothLEAdvertisementReceivedEventArgs;
using ABI::Windows::Devices::Bluetooth::Advertisement::IBluetoothLEAdvertisementWatcher;
using ABI::Windows::Devices::Bluetooth::Advertisement::IBluetoothLEManufacturerData;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattCharacteristic;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattCharacteristicProperties;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::
    GattCharacteristicProperties_WriteWithoutResponse;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattCharacteristicsResult;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::
    GattClientCharacteristicConfigurationDescriptorValue_Notify;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattCommunicationStatus;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattCommunicationStatus_Success;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattDeviceService;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattDeviceServicesResult;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattSession;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattValueChangedEventArgs;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattWriteOption_WriteWithoutResponse;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::GattWriteOption_WriteWithResponse;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::IGattCharacteristic;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::IGattCharacteristicsResult;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::IGattDeviceService;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::IGattDeviceService3;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::IGattDeviceServicesResult;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::IGattSession;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::IGattSessionStatics;
using ABI::Windows::Devices::Bluetooth::GenericAttributeProfile::IGattValueChangedEventArgs;
using ABI::Windows::Foundation::IAsyncOperation;
using ABI::Windows::Foundation::IAsyncOperationCompletedHandler;
using ABI::Windows::Foundation::IClosable;
using ABI::Windows::Foundation::ITypedEventHandler;
using ABI::Windows::Foundation::Collections::IVector;
using ABI::Windows::Foundation::Collections::IVectorView;
using ABI::Windows::Foundation::Metadata::IApiInformationStatics;
using ABI::Windows::Storage::Streams::IBuffer;
using ABI::Windows::Storage::Streams::IDataWriter;
using Windows::Storage::Streams::IBufferByteAccess;

using Clock = std::chrono::steady_clock;

// WinRT interfaces forward-declared or omitted in current mingw-w64 headers, defined locally with
// their exact Windows.Devices.winmd ABI vtable layout and IIDs so future mingw-w64 updates never
// cause redefinition conflicts.

constexpr IID IID_IBluetoothLEDevice3Abi = {
    0xaee9e493, 0x44ac, 0x40dc, {0xaf, 0x33, 0xb2, 0xc1, 0x3c, 0x01, 0xca, 0x46}};

struct IBluetoothLEDevice3Abi : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_DeviceAccessInformation(IInspectable** value) = 0;
    virtual HRESULT STDMETHODCALLTYPE RequestAccessAsync(IInspectable** operation) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetGattServicesAsync(
        IAsyncOperation<GattDeviceServicesResult*>** operation) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetGattServicesWithCacheModeAsync(
        BluetoothCacheMode cache_mode, IAsyncOperation<GattDeviceServicesResult*>** operation) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetGattServicesForUuidAsync(
        GUID service_uuid, IAsyncOperation<GattDeviceServicesResult*>** operation) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetGattServicesForUuidWithCacheModeAsync(
        GUID service_uuid, BluetoothCacheMode cache_mode,
        IAsyncOperation<GattDeviceServicesResult*>** operation) = 0;
};

constexpr IID IID_IBluetoothLEDevice4Abi = {
    0x2b605031, 0x2248, 0x4b2f, {0xac, 0xf0, 0x7c, 0xee, 0x36, 0xfc, 0x58, 0x70}};

struct IBluetoothLEDevice4Abi : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_BluetoothDeviceId(IBluetoothDeviceId** value) = 0;
};

// IID: f2f44344-7372-5f7b-9b34-29c944f5a715
struct IBluetoothLEPreferredConnectionParametersAbi : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_LinkTimeout(UINT16* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ConnectionLatency(UINT16* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_MinConnectionInterval(UINT16* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_MaxConnectionInterval(UINT16* value) = 0;
};

constexpr IID IID_IBluetoothLEPreferredConnectionParametersStaticsAbi = {
    0x0e3e8edc, 0x2751, 0x55aa, {0xa8, 0x38, 0x8f, 0xae, 0xee, 0x81, 0x8d, 0x72}};

struct IBluetoothLEPreferredConnectionParametersStaticsAbi : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_Balanced(
        IBluetoothLEPreferredConnectionParametersAbi** value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ThroughputOptimized(
        IBluetoothLEPreferredConnectionParametersAbi** value) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_PowerOptimized(
        IBluetoothLEPreferredConnectionParametersAbi** value) = 0;
};

// IID: 8a375276-a528-5266-b661-cce6a5ff9739
struct IBluetoothLEPreferredConnectionParametersRequestAbi : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_Status(INT32* value) = 0;
};

constexpr IID IID_IBluetoothLEDevice6Abi = {
    0xca7190ef, 0x0cae, 0x573c, {0xa1, 0xca, 0xe1, 0xfc, 0x5b, 0xfc, 0x39, 0xe2}};

struct IBluetoothLEDevice6Abi : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE GetConnectionParameters(IInspectable** result) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetConnectionPhy(IInspectable** result) = 0;
    virtual HRESULT STDMETHODCALLTYPE RequestPreferredConnectionParameters(
        IBluetoothLEPreferredConnectionParametersAbi* preferred_parameters,
        IBluetoothLEPreferredConnectionParametersRequestAbi** result) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_ConnectionParametersChanged(
        IUnknown* handler, EventRegistrationToken* token) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_ConnectionParametersChanged(
        EventRegistrationToken token) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_ConnectionPhyChanged(
        IUnknown* handler, EventRegistrationToken* token) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_ConnectionPhyChanged(
        EventRegistrationToken token) = 0;
};

constexpr wchar_t RuntimeClass_PreferredConnectionParameters[] =
    L"Windows.Devices.Bluetooth.BluetoothLEPreferredConnectionParameters";

std::string FormatHResult(HRESULT hr) {
    LPWSTR buffer = nullptr;
    const DWORD chars = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, static_cast<DWORD>(hr), MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPWSTR>(&buffer), 0, nullptr);
    if (chars == 0 || !buffer) {
        return fmt::format("HRESULT 0x{:08X}", static_cast<u32>(hr));
    }
    DWORD trimmed = chars;
    while (trimmed > 0 &&
           (buffer[trimmed - 1] == L'\r' || buffer[trimmed - 1] == L'\n' ||
            buffer[trimmed - 1] == L' ')) {
        --trimmed;
    }
    std::string out;
    if (trimmed > 0) {
        const int needed = WideCharToMultiByte(CP_UTF8, 0, buffer, static_cast<int>(trimmed),
                                               nullptr, 0, nullptr, nullptr);
        if (needed > 0) {
            out.resize(static_cast<std::size_t>(needed));
            WideCharToMultiByte(CP_UTF8, 0, buffer, static_cast<int>(trimmed), out.data(), needed,
                                nullptr, nullptr);
        }
    }
    LocalFree(buffer);
    if (out.empty()) {
        return fmt::format("HRESULT 0x{:08X}", static_cast<u32>(hr));
    }
    return out;
}

class HResultError : public std::exception {
public:
    explicit HResultError(HRESULT hr_) : hr{hr_}, message{FormatHResult(hr_)} {}

    [[nodiscard]] HRESULT Code() const noexcept {
        return hr;
    }

    [[nodiscard]] const std::string& Message() const noexcept {
        return message;
    }

    [[nodiscard]] const char* what() const noexcept override {
        return message.c_str();
    }

private:
    HRESULT hr;
    std::string message;
};

void CheckHr(HRESULT hr) {
    if (FAILED(hr)) {
        throw HResultError{hr};
    }
}

template <typename T>
class ComPtr {
public:
    ComPtr() = default;
    ComPtr(std::nullptr_t) {}

    ComPtr(const ComPtr& other) : ptr{other.ptr} {
        if (ptr) {
            ptr->AddRef();
        }
    }

    ComPtr(ComPtr&& other) noexcept : ptr{std::exchange(other.ptr, nullptr)} {}

    ~ComPtr() {
        Reset();
    }

    ComPtr& operator=(const ComPtr& other) {
        if (this != &other) {
            if (other.ptr) {
                other.ptr->AddRef();
            }
            T* old = std::exchange(ptr, other.ptr);
            if (old) {
                old->Release();
            }
        }
        return *this;
    }

    ComPtr& operator=(ComPtr&& other) noexcept {
        if (this != &other) {
            T* old = std::exchange(ptr, std::exchange(other.ptr, nullptr));
            if (old) {
                old->Release();
            }
        }
        return *this;
    }

    ComPtr& operator=(std::nullptr_t) {
        Reset();
        return *this;
    }

    static ComPtr Adopt(T* raw) noexcept {
        ComPtr out;
        out.ptr = raw;
        return out;
    }

    static ComPtr Copy(T* raw) noexcept {
        ComPtr out;
        out.ptr = raw;
        if (out.ptr) {
            out.ptr->AddRef();
        }
        return out;
    }

    void Reset() noexcept {
        if (T* old = std::exchange(ptr, nullptr)) {
            old->Release();
        }
    }

    T* Get() const noexcept {
        return ptr;
    }

    T** Put() noexcept {
        Reset();
        return &ptr;
    }

    void** PutVoid() noexcept {
        Reset();
        return reinterpret_cast<void**>(&ptr);
    }

    T* operator->() const noexcept {
        return ptr;
    }

    explicit operator bool() const noexcept {
        return ptr != nullptr;
    }

    template <typename U>
    HRESULT As(ComPtr<U>& out) const noexcept {
        if (!ptr) {
            out.Reset();
            return E_POINTER;
        }
        return ptr->QueryInterface(__uuidof(U), out.PutVoid());
    }

    template <typename U>
    HRESULT As(REFIID iid, ComPtr<U>& out) const noexcept {
        if (!ptr) {
            out.Reset();
            return E_POINTER;
        }
        return ptr->QueryInterface(iid, out.PutVoid());
    }

private:
    T* ptr{};
};

class HStringRef {
public:
    template <std::size_t N>
    explicit HStringRef(const wchar_t (&str)[N]) {
        CheckHr(WindowsCreateStringReference(str, static_cast<UINT32>(N - 1), &header, &hstring));
    }

    explicit HStringRef(std::wstring_view str) {
        CheckHr(WindowsCreateStringReference(str.data(), static_cast<UINT32>(str.size()), &header,
                                             &hstring));
    }

    HStringRef(const HStringRef&) = delete;
    HStringRef& operator=(const HStringRef&) = delete;

    [[nodiscard]] HSTRING Get() const noexcept {
        return hstring;
    }

private:
    HSTRING_HEADER header{};
    HSTRING hstring{};
};

class RoInitGuard {
public:
    RoInitGuard() {
        const HRESULT hr = RoInitialize(RO_INIT_MULTITHREADED);
        initialized = SUCCEEDED(hr);
        if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) {
            LOG_WARNING(Input, "RoInitialize failed: {}", FormatHResult(hr));
        }
    }

    ~RoInitGuard() {
        if (initialized) {
            RoUninitialize();
        }
    }

    RoInitGuard(const RoInitGuard&) = delete;
    RoInitGuard& operator=(const RoInitGuard&) = delete;

private:
    bool initialized{};
};

template <typename TFactory>
ComPtr<TFactory> GetActivationFactory(std::wstring_view class_name, REFIID iid) {
    ComPtr<TFactory> factory;
    HStringRef name{class_name};
    CheckHr(RoGetActivationFactory(name.Get(), iid, factory.PutVoid()));
    return factory;
}

template <typename TFactory>
ComPtr<TFactory> GetActivationFactory(std::wstring_view class_name) {
    return GetActivationFactory<TFactory>(class_name, __uuidof(TFactory));
}

template <typename TInterface>
ComPtr<TInterface> ActivateInstance(std::wstring_view class_name) {
    ComPtr<IInspectable> inspectable;
    HStringRef name{class_name};
    CheckHr(RoActivateInstance(name.Get(), inspectable.Put()));
    ComPtr<TInterface> out;
    CheckHr(inspectable.As(out));
    return out;
}

void CloseIfClosable(IUnknown* obj) {
    if (!obj) {
        return;
    }
    ComPtr<IClosable> closable;
    if (SUCCEEDED(obj->QueryInterface(__uuidof(IClosable), closable.PutVoid())) && closable) {
        CheckHr(closable->Close());
    }
}

struct AwaitState {
    std::mutex mutex;
    std::condition_variable cv;
    bool done{};
    AsyncStatus status{AsyncStatus::Started};
};

template <typename TResult>
class AsyncCompletedHandler final : public IAsyncOperationCompletedHandler<TResult>,
                                    public IAgileObject {
public:
    explicit AsyncCompletedHandler(std::shared_ptr<AwaitState> state_) : state{std::move(state_)} {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) {
            return E_POINTER;
        }
        if (IsEqualIID(riid, IID_IUnknown) ||
            IsEqualIID(riid, __uuidof(IAsyncOperationCompletedHandler<TResult>))) {
            *ppv = static_cast<IAsyncOperationCompletedHandler<TResult>*>(this);
        } else if (IsEqualIID(riid, IID_IAgileObject)) {
            *ppv = static_cast<IAgileObject*>(this);
        } else {
            *ppv = nullptr;
            return E_NOINTERFACE;
        }
        AddRef();
        return S_OK;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return ref_count.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG remaining = ref_count.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (remaining == 0) {
            delete this;
        }
        return remaining;
    }

    HRESULT STDMETHODCALLTYPE Invoke(IAsyncOperation<TResult>*, AsyncStatus status) override {
        {
            std::scoped_lock lock{state->mutex};
            state->status = status;
            state->done = true;
        }
        state->cv.notify_all();
        return S_OK;
    }

private:
    std::atomic<ULONG> ref_count{1};
    std::shared_ptr<AwaitState> state;
};

template <typename TResult>
void WaitForAsyncOperation(IAsyncOperation<TResult>* op) {
    if (!op) {
        throw HResultError{E_POINTER};
    }
    auto state = std::make_shared<AwaitState>();
    auto handler = ComPtr<IAsyncOperationCompletedHandler<TResult>>::Adopt(
        new AsyncCompletedHandler<TResult>(state));
    CheckHr(op->put_Completed(handler.Get()));
    AsyncStatus final_status = AsyncStatus::Started;
    {
        std::unique_lock lock{state->mutex};
        state->cv.wait(lock, [&] { return state->done; });
        final_status = state->status;
    }
    if (final_status != AsyncStatus::Completed) {
        ComPtr<IAsyncInfo> info;
        if (SUCCEEDED(op->QueryInterface(__uuidof(IAsyncInfo), info.PutVoid())) && info) {
            HRESULT error_code = S_OK;
            if (SUCCEEDED(info->get_ErrorCode(&error_code)) && FAILED(error_code)) {
                throw HResultError{error_code};
            }
        }
        throw HResultError{final_status == AsyncStatus::Canceled ? E_ABORT : E_FAIL};
    }
}

template <typename TInterface, typename TResult>
ComPtr<TInterface> AwaitObject(IAsyncOperation<TResult>* op) {
    WaitForAsyncOperation(op);
    ComPtr<TInterface> result;
    CheckHr(op->GetResults(result.Put()));
    return result;
}

template <typename TValue>
TValue AwaitValue(IAsyncOperation<TValue>* op) {
    WaitForAsyncOperation(op);
    TValue result{};
    CheckHr(op->GetResults(&result));
    return result;
}

template <typename TSender, typename TArgs, typename Fn>
class TypedEventHandlerImpl final : public ITypedEventHandler<TSender, TArgs>, public IAgileObject {
public:
    using HandlerInterface = ITypedEventHandler<TSender, TArgs>;
    using SenderAbi = typename ABI::Windows::Foundation::Internal::GetAbiType<
        typename HandlerInterface::TSender_complex>::type;
    using ArgsAbi = typename ABI::Windows::Foundation::Internal::GetAbiType<
        typename HandlerInterface::TArgs_complex>::type;

    explicit TypedEventHandlerImpl(Fn&& fn_) : fn{std::move(fn_)} {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) {
            return E_POINTER;
        }
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, __uuidof(HandlerInterface))) {
            *ppv = static_cast<HandlerInterface*>(this);
        } else if (IsEqualIID(riid, IID_IAgileObject)) {
            *ppv = static_cast<IAgileObject*>(this);
        } else {
            *ppv = nullptr;
            return E_NOINTERFACE;
        }
        AddRef();
        return S_OK;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return ref_count.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG remaining = ref_count.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (remaining == 0) {
            delete this;
        }
        return remaining;
    }

    HRESULT STDMETHODCALLTYPE Invoke(SenderAbi sender, ArgsAbi args) override {
        try {
            fn(sender, args);
        } catch (...) {
        }
        return S_OK;
    }

private:
    std::atomic<ULONG> ref_count{1};
    Fn fn;
};

template <typename TSender, typename TArgs, typename Fn>
ComPtr<ITypedEventHandler<TSender, TArgs>> MakeTypedEventHandler(Fn&& fn) {
    return ComPtr<ITypedEventHandler<TSender, TArgs>>::Adopt(
        new TypedEventHandlerImpl<TSender, TArgs, std::decay_t<Fn>>(std::forward<Fn>(fn)));
}

template <typename TSource>
class EventRevoker {
public:
    using RemoveFn = HRESULT (STDMETHODCALLTYPE TSource::*)(EventRegistrationToken);

    EventRevoker() = default;
    EventRevoker(ComPtr<TSource> source_, RemoveFn remove_fn_, EventRegistrationToken token_)
        : source{std::move(source_)}, remove_fn{remove_fn_}, token{token_} {}

    EventRevoker(const EventRevoker&) = delete;
    EventRevoker& operator=(const EventRevoker&) = delete;

    EventRevoker(EventRevoker&& other) noexcept
        : source{std::move(other.source)}, remove_fn{other.remove_fn},
          token{std::exchange(other.token, EventRegistrationToken{})} {
        other.remove_fn = nullptr;
    }

    EventRevoker& operator=(EventRevoker&& other) noexcept {
        if (this != &other) {
            RevokeNoThrow();
            source = std::move(other.source);
            remove_fn = other.remove_fn;
            token = std::exchange(other.token, EventRegistrationToken{});
            other.remove_fn = nullptr;
        }
        return *this;
    }

    ~EventRevoker() {
        RevokeNoThrow();
    }

    void Revoke() {
        if (source && remove_fn) {
            auto s = std::move(source);
            auto fn = std::exchange(remove_fn, nullptr);
            const auto t = std::exchange(token, EventRegistrationToken{});
            CheckHr((s.Get()->*fn)(t));
        }
    }

    void RevokeNoThrow() noexcept {
        if (source && remove_fn) {
            auto s = std::move(source);
            auto fn = std::exchange(remove_fn, nullptr);
            const auto t = std::exchange(token, EventRegistrationToken{});
            (void)(s.Get()->*fn)(t);
        }
    }

private:
    ComPtr<TSource> source;
    RemoveFn remove_fn{};
    EventRegistrationToken token{};
};

struct BufferSpan {
    ComPtr<IBufferByteAccess> owner;
    std::span<const u8> data;
};

BufferSpan ViewBuffer(IBuffer* buffer) {
    if (!buffer) {
        return {};
    }
    UINT32 length = 0;
    if (FAILED(buffer->get_Length(&length)) || length == 0) {
        return {};
    }
    ComPtr<IBufferByteAccess> access;
    if (FAILED(buffer->QueryInterface(__uuidof(IBufferByteAccess), access.PutVoid())) || !access) {
        return {};
    }
    byte* bytes = nullptr;
    if (FAILED(access->Buffer(&bytes)) || !bytes) {
        return {};
    }
    return {std::move(access), {reinterpret_cast<const u8*>(bytes), length}};
}

constexpr u16 NintendoCompanyId = 0x0553;

struct Product {
    u16 product_id;
    const char* name;
};

constexpr std::array SupportedProducts{
    Product{Switch2::ProControllerProductId, "Nintendo Switch 2 Pro Controller (Bluetooth)"},
};

constexpr GUID InputReportUuid{
    0xab7de9be, 0x89fe, 0x49ad, {0x82, 0x8f, 0x11, 0x8f, 0x09, 0xdf, 0x7f, 0xd2}};
constexpr GUID VibrationUuid{
    0xcc483f51, 0x9258, 0x427d, {0xa9, 0x39, 0x63, 0x0c, 0x31, 0xf7, 0x2b, 0x05}};
constexpr GUID CommandUuid{
    0x649d4ac9, 0x8eb7, 0x4e6c, {0xaf, 0x44, 0x1e, 0xa5, 0x4f, 0xe5, 0xf0, 0x05}};
constexpr GUID CommandResponseUuid{
    0xc765a961, 0xd9d8, 0x4d36, {0xa2, 0x0a, 0x53, 0x15, 0xb1, 0x11, 0x83, 0x6a}};

constexpr auto CommandTimeout = std::chrono::seconds{3};
constexpr auto RumbleInterval = std::chrono::milliseconds{12};
constexpr auto MeasureTime = std::chrono::seconds{1};
constexpr auto StaleAfter = std::chrono::seconds{5};
constexpr auto RetryAfter = std::chrono::seconds{5};
constexpr auto WatcherCheckInterval = std::chrono::seconds{1};
constexpr std::size_t MaxQueuedMotion = 64;

struct ButtonBinding {
    SDL_GamepadButton button;
    u32 bits;
};

// In the order SDL's virtual joystick driver numbers the buttons of its gamepad mapping. The extra
// buttons match SDL's USB driver: Capture is misc1, C misc2, GR and GL the first right and left
// paddles.
constexpr std::array ButtonBindings{
    ButtonBinding{SDL_GAMEPAD_BUTTON_SOUTH, Switch2::B},
    ButtonBinding{SDL_GAMEPAD_BUTTON_EAST, Switch2::A},
    ButtonBinding{SDL_GAMEPAD_BUTTON_WEST, Switch2::Y},
    ButtonBinding{SDL_GAMEPAD_BUTTON_NORTH, Switch2::X},
    ButtonBinding{SDL_GAMEPAD_BUTTON_BACK, Switch2::Minus},
    ButtonBinding{SDL_GAMEPAD_BUTTON_GUIDE, Switch2::Home},
    ButtonBinding{SDL_GAMEPAD_BUTTON_START, Switch2::Plus},
    ButtonBinding{SDL_GAMEPAD_BUTTON_LEFT_STICK, Switch2::LeftStick},
    ButtonBinding{SDL_GAMEPAD_BUTTON_RIGHT_STICK, Switch2::RightStick},
    ButtonBinding{SDL_GAMEPAD_BUTTON_LEFT_SHOULDER, Switch2::L},
    ButtonBinding{SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, Switch2::R},
    ButtonBinding{SDL_GAMEPAD_BUTTON_DPAD_UP, Switch2::Up},
    ButtonBinding{SDL_GAMEPAD_BUTTON_DPAD_DOWN, Switch2::Down},
    ButtonBinding{SDL_GAMEPAD_BUTTON_DPAD_LEFT, Switch2::Left},
    ButtonBinding{SDL_GAMEPAD_BUTTON_DPAD_RIGHT, Switch2::Right},
    ButtonBinding{SDL_GAMEPAD_BUTTON_MISC1, Switch2::Capture},
    ButtonBinding{SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1, Switch2::GR},
    ButtonBinding{SDL_GAMEPAD_BUTTON_LEFT_PADDLE1, Switch2::GL},
    ButtonBinding{SDL_GAMEPAD_BUTTON_MISC2, Switch2::C},
};

struct MotionEvent {
    u64 timestamp_ns;
    Switch2::MotionSample sample;
};

struct Pad {
    u64 address{};
    const Product* product{};

    ComPtr<IBluetoothLEDevice> device;
    ComPtr<IGattSession> session;
    ComPtr<IGattCharacteristic> input;
    ComPtr<IGattCharacteristic> command;
    ComPtr<IGattCharacteristic> command_response;
    ComPtr<IGattCharacteristic> vibration;
    ComPtr<IBluetoothLEPreferredConnectionParametersRequestAbi> connection_request;
    EventRevoker<IBluetoothLEDevice> status_revoker;
    EventRevoker<IGattCharacteristic> input_revoker;
    EventRevoker<IGattCharacteristic> response_revoker;

    Switch2::StickCalibration left_calibration{};
    Switch2::StickCalibration right_calibration{};
    std::array<f32, 3> gyro_bias{};

    std::mutex mutex;
    std::condition_variable response_cv;
    std::optional<std::vector<u8>> response;
    // Shutdown began: waits on response_cv return and no new command is sent.
    bool stopping{};
    Switch2::InputReport report{};
    std::vector<MotionEvent> motion;
    Clock::time_point last_report{};
    Clock::time_point measure_start{};
    u32 measure_first_tick{};
    u32 measure_reports{};
    u32 last_tick{};
    u64 tick_wraps{};
    std::optional<Switch2::ImuTimebase> timebase;
    f32 report_rate{};

    std::atomic<bool> ready{false};
    std::atomic<bool> lost{false};
    bool closed{};

    std::atomic<u32> rumble{};
    u32 sent_rumble{};
    u8 rumble_sequence{};
    Clock::time_point next_rumble{};
    std::atomic<int> player_index{-1};
    std::atomic<bool> led_dirty{false};

    SDL_JoystickID joystick_id{};
    SDL_Joystick* joystick{};
    std::vector<MotionEvent> motion_out;
};

std::string FormatAddress(u64 address) {
    return fmt::format("{:012X}", address);
}

GattCommunicationStatus Write(IGattCharacteristic* characteristic, std::span<const u8> data) {
    auto writer = ActivateInstance<IDataWriter>(RuntimeClass_Windows_Storage_Streams_DataWriter);
    CheckHr(writer->WriteBytes(static_cast<UINT32>(data.size()),
                               const_cast<BYTE*>(reinterpret_cast<const BYTE*>(data.data()))));
    ComPtr<IBuffer> buffer;
    CheckHr(writer->DetachBuffer(buffer.Put()));
    GattCharacteristicProperties props{};
    CheckHr(characteristic->get_CharacteristicProperties(&props));
    const bool without_response =
        (static_cast<u32>(props) &
         static_cast<u32>(GattCharacteristicProperties_WriteWithoutResponse)) != 0;
    ComPtr<IAsyncOperation<GattCommunicationStatus>> op;
    CheckHr(characteristic->WriteValueWithOptionAsync(
        buffer.Get(),
        without_response ? GattWriteOption_WriteWithoutResponse : GattWriteOption_WriteWithResponse,
        op.Put()));
    return AwaitValue(op.Get());
}

bool Stopping(Pad& pad) {
    std::scoped_lock lock{pad.mutex};
    return pad.stopping;
}

void Stop(Pad& pad) {
    {
        std::scoped_lock lock{pad.mutex};
        pad.stopping = true;
    }
    pad.response_cv.notify_all();
}

// Waits a second between retries; returns true when shutdown began instead.
bool RetryWaitStopped(Pad& pad) {
    std::unique_lock lock{pad.mutex};
    return pad.response_cv.wait_for(lock, std::chrono::seconds{1}, [&] { return pad.stopping; });
}

bool EnableNotify(Pad& pad, IGattCharacteristic* characteristic) {
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (attempt > 0 ? RetryWaitStopped(pad) : Stopping(pad)) {
            return false;
        }
        ComPtr<IAsyncOperation<GattCommunicationStatus>> op;
        CheckHr(characteristic->WriteClientCharacteristicConfigurationDescriptorAsync(
            GattClientCharacteristicConfigurationDescriptorValue_Notify, op.Put()));
        if (AwaitValue(op.Get()) == GattCommunicationStatus_Success) {
            return true;
        }
    }
    return false;
}

std::optional<std::vector<u8>> SendCommand(Pad& pad, std::span<const u8> packet) {
    {
        std::scoped_lock lock{pad.mutex};
        if (pad.stopping) {
            return std::nullopt;
        }
        pad.response.reset();
    }
    if (Write(pad.command.Get(), packet) != GattCommunicationStatus_Success) {
        return std::nullopt;
    }
    std::unique_lock lock{pad.mutex};
    pad.response_cv.wait_for(lock, CommandTimeout,
                             [&] { return pad.stopping || pad.response.has_value(); });
    if (pad.stopping || !pad.response) {
        return std::nullopt;
    }
    return std::exchange(pad.response, std::nullopt);
}

std::optional<std::vector<u8>> ReadFlash(Pad& pad, u32 address) {
    const auto response =
        SendCommand(pad, Switch2::BuildFlashReadCommand(address, Switch2::FlashBlockSize,
                                                        Switch2::Transport::Ble));
    if (!response) {
        return std::nullopt;
    }
    const auto block = Switch2::ParseFlashReadResponse(*response, address, Switch2::FlashBlockSize);
    if (!block) {
        return std::nullopt;
    }
    return std::vector<u8>(block->begin(), block->end());
}

void ReadCalibration(Pad& pad) {
    const auto warn = [&](u32 address) {
        if (!Stopping(pad)) {
            LOG_WARNING(Input, "Switch 2 controller {}: couldn't read flash at {:X}",
                        FormatAddress(pad.address), address);
        }
    };
    if (const auto block = ReadFlash(pad, Switch2::GyroBiasAddress)) {
        pad.gyro_bias = Switch2::ParseGyroBias(*block);
    } else {
        warn(Switch2::GyroBiasAddress);
    }
    if (const auto block = ReadFlash(pad, Switch2::FactoryLeftStickAddress)) {
        pad.left_calibration = Switch2::ParseFactoryStickCalibration(*block);
    } else {
        warn(Switch2::FactoryLeftStickAddress);
    }
    if (const auto block = ReadFlash(pad, Switch2::FactoryRightStickAddress)) {
        pad.right_calibration = Switch2::ParseFactoryStickCalibration(*block);
    } else {
        warn(Switch2::FactoryRightStickAddress);
    }
    if (const auto block = ReadFlash(pad, Switch2::UserLeftStickAddress)) {
        pad.left_calibration =
            Switch2::ParseUserStickCalibration(*block).value_or(pad.left_calibration);
    }
    if (const auto block = ReadFlash(pad, Switch2::UserRightStickAddress)) {
        pad.right_calibration =
            Switch2::ParseUserStickCalibration(*block).value_or(pad.right_calibration);
    }
}

void OnResponse(Pad& pad, std::span<const u8> data) {
    {
        std::scoped_lock lock{pad.mutex};
        pad.response.emplace(data.begin(), data.end());
    }
    pad.response_cv.notify_all();
}

// Waits a second of reports to learn the report rate, given to SDL as the sensor rate, and the
// IMU timestamp unit. SDL's USB driver does the same against its fixed 4 ms report interval.
void MeasureTimebase(Pad& pad, const Switch2::InputReport& report, Clock::time_point now) {
    if (pad.measure_reports++ == 0) {
        pad.measure_start = now;
        pad.measure_first_tick = report.imu_timestamp;
        return;
    }
    const auto elapsed = now - pad.measure_start;
    if (elapsed < MeasureTime) {
        return;
    }
    const auto host_ns =
        static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    const u32 ticks = report.imu_timestamp - pad.measure_first_tick;
    pad.timebase =
        pad.measure_first_tick != 0 && report.imu_timestamp != 0
            ? Switch2::EstimateImuTimebase(ticks, host_ns).value_or(Switch2::ImuTimebase{})
            : Switch2::ImuTimebase{};
    pad.report_rate = static_cast<f32>(pad.measure_reports - 1) * 1e9f / static_cast<f32>(host_ns);
    LOG_INFO(Input, "Switch 2 controller {}: {:.1f} reports per second, IMU tick {:.1f} ns",
             FormatAddress(pad.address), pad.report_rate,
             static_cast<f64>(pad.timebase->tenth_ns_per_tick) / 10.0);
    pad.ready = true;
}

void OnInput(Pad& pad, std::span<const u8> data) {
    const auto report = Switch2::ParseInputReport(data, Switch2::Transport::Ble);
    if (!report) {
        return;
    }
    const auto now = Clock::now();
    std::scoped_lock lock{pad.mutex};
    pad.report = *report;
    pad.last_report = now;
    // A zero timestamp has no sample, so it must not count as a wrap.
    if (report->imu_timestamp != 0) {
        if (report->imu_timestamp < pad.last_tick) {
            ++pad.tick_wraps;
        }
        pad.last_tick = report->imu_timestamp;
    }
    if (!pad.timebase) {
        MeasureTimebase(pad, *report, now);
        return;
    }
    if (report->imu_timestamp == 0 || pad.motion.size() >= MaxQueuedMotion) {
        return;
    }
    const u64 ticks = (pad.tick_wraps << 32) | report->imu_timestamp;
    pad.motion.push_back({
        .timestamp_ns = ticks * pad.timebase->tenth_ns_per_tick / 10,
        .sample = Switch2::ConvertMotion(*report, pad.gyro_bias, pad.timebase->gyro_coefficient),
    });
}

bool FindCharacteristics(Pad& pad) {
    ComPtr<IBluetoothLEDevice3Abi> device3;
    CheckHr(pad.device.As(IID_IBluetoothLEDevice3Abi, device3));
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (attempt > 0 ? RetryWaitStopped(pad) : Stopping(pad)) {
            return false;
        }
        ComPtr<IAsyncOperation<GattDeviceServicesResult*>> services_op;
        CheckHr(device3->GetGattServicesWithCacheModeAsync(BluetoothCacheMode_Uncached,
                                                           services_op.Put()));
        const auto services_result = AwaitObject<IGattDeviceServicesResult>(services_op.Get());
        if (!services_result) {
            continue;
        }
        GattCommunicationStatus services_status{};
        CheckHr(services_result->get_Status(&services_status));
        if (services_status != GattCommunicationStatus_Success) {
            continue;
        }
        ComPtr<IVectorView<GattDeviceService*>> services;
        CheckHr(services_result->get_Services(services.Put()));
        if (!services) {
            continue;
        }
        UINT32 service_count = 0;
        CheckHr(services->get_Size(&service_count));
        for (UINT32 si = 0; si < service_count; ++si) {
            if (Stopping(pad)) {
                return false;
            }
            ComPtr<IGattDeviceService> service;
            CheckHr(services->GetAt(si, service.Put()));
            if (!service) {
                continue;
            }
            ComPtr<IGattDeviceService3> service3;
            CheckHr(service.As(service3));
            ComPtr<IAsyncOperation<GattCharacteristicsResult*>> chars_op;
            CheckHr(service3->GetCharacteristicsWithCacheModeAsync(BluetoothCacheMode_Uncached,
                                                                   chars_op.Put()));
            const auto chars_result = AwaitObject<IGattCharacteristicsResult>(chars_op.Get());
            if (!chars_result) {
                continue;
            }
            GattCommunicationStatus chars_status{};
            CheckHr(chars_result->get_Status(&chars_status));
            if (chars_status != GattCommunicationStatus_Success) {
                continue;
            }
            ComPtr<IVectorView<GattCharacteristic*>> characteristics;
            CheckHr(chars_result->get_Characteristics(characteristics.Put()));
            if (!characteristics) {
                continue;
            }
            UINT32 char_count = 0;
            CheckHr(characteristics->get_Size(&char_count));
            for (UINT32 ci = 0; ci < char_count; ++ci) {
                ComPtr<IGattCharacteristic> characteristic;
                CheckHr(characteristics->GetAt(ci, characteristic.Put()));
                if (!characteristic) {
                    continue;
                }
                GUID uuid{};
                CheckHr(characteristic->get_Uuid(&uuid));
                if (IsEqualGUID(uuid, InputReportUuid)) {
                    pad.input = std::move(characteristic);
                } else if (IsEqualGUID(uuid, CommandUuid)) {
                    pad.command = std::move(characteristic);
                } else if (IsEqualGUID(uuid, CommandResponseUuid)) {
                    pad.command_response = std::move(characteristic);
                } else if (IsEqualGUID(uuid, VibrationUuid)) {
                    pad.vibration = std::move(characteristic);
                }
            }
        }
        if (pad.input && pad.command && pad.command_response) {
            return true;
        }
    }
    return false;
}

void ClosePad(Pad& pad) {
    try {
        pad.input_revoker.Revoke();
        pad.response_revoker.Revoke();
        pad.status_revoker.Revoke();
        CloseIfClosable(pad.connection_request.Get());
        CloseIfClosable(pad.session.Get());
        CloseIfClosable(pad.device.Get());
    } catch (const HResultError& error) {
        LOG_WARNING(Input, "Switch 2 controller {}: closing failed: {}", FormatAddress(pad.address),
                    error.Message());
    }
    // Always release WinRT objects inside the COM apartment before thread teardown.
    pad.input_revoker.RevokeNoThrow();
    pad.response_revoker.RevokeNoThrow();
    pad.status_revoker.RevokeNoThrow();
    pad.connection_request.Reset();
    pad.vibration.Reset();
    pad.command_response.Reset();
    pad.command.Reset();
    pad.input.Reset();
    pad.session.Reset();
    pad.device.Reset();
}

// Shutdown (Stop) ends the waits between the GATT operations, and each operation checks it before
// it starts. An operation already in flight, or one started just as Stop lands, still runs to the
// end.
bool Connect(const std::shared_ptr<Pad>& pad) {
    const u64 address = pad->address;
    const std::weak_ptr<Pad> weak = pad;
    const auto fail = [&](std::string_view reason) {
        if (Stopping(*pad)) {
            LOG_INFO(Input, "Switch 2 controller {}: connecting stopped for shutdown",
                     FormatAddress(address));
        } else {
            LOG_WARNING(Input, "Switch 2 controller {}: {}", FormatAddress(address), reason);
        }
        ClosePad(*pad);
        return false;
    };
    try {
        if (Stopping(*pad)) {
            return fail({});
        }
        const auto device_statics = GetActivationFactory<IBluetoothLEDeviceStatics>(
            RuntimeClass_Windows_Devices_Bluetooth_BluetoothLEDevice);
        ComPtr<IAsyncOperation<BluetoothLEDevice*>> device_op;
        CheckHr(device_statics->FromBluetoothAddressAsync(address, device_op.Put()));
        pad->device = AwaitObject<IBluetoothLEDevice>(device_op.Get());
        if (!pad->device) {
            return fail("couldn't open the Bluetooth device");
        }
        if (Stopping(*pad)) {
            return fail({});
        }
        ComPtr<IBluetoothLEDevice4Abi> device4;
        CheckHr(pad->device.As(IID_IBluetoothLEDevice4Abi, device4));
        ComPtr<IBluetoothDeviceId> device_id;
        CheckHr(device4->get_BluetoothDeviceId(device_id.Put()));
        const auto session_statics = GetActivationFactory<IGattSessionStatics>(
            RuntimeClass_Windows_Devices_Bluetooth_GenericAttributeProfile_GattSession);
        ComPtr<IAsyncOperation<GattSession*>> session_op;
        CheckHr(session_statics->FromDeviceIdAsync(device_id.Get(), session_op.Put()));
        pad->session = AwaitObject<IGattSession>(session_op.Get());
        if (!pad->session) {
            return fail("couldn't create a GATT session");
        }
        CheckHr(pad->session->put_MaintainConnection(TRUE));
        if (!FindCharacteristics(*pad)) {
            return fail("couldn't read its GATT services; remove it from Windows' Bluetooth "
                        "devices if it is paired there");
        }
        {
            auto handler = MakeTypedEventHandler<GattCharacteristic*, GattValueChangedEventArgs*>(
                [weak](IGattCharacteristic*, IGattValueChangedEventArgs* args) {
                    if (!args) {
                        return;
                    }
                    if (const auto locked = weak.lock()) {
                        ComPtr<IBuffer> buf;
                        if (SUCCEEDED(args->get_CharacteristicValue(buf.Put())) && buf) {
                            const auto span = ViewBuffer(buf.Get());
                            OnResponse(*locked, span.data);
                        }
                    }
                });
            EventRegistrationToken token{};
            CheckHr(pad->command_response->add_ValueChanged(handler.Get(), &token));
            pad->response_revoker = EventRevoker<IGattCharacteristic>{
                pad->command_response, &IGattCharacteristic::remove_ValueChanged, token};
        }
        if (!EnableNotify(*pad, pad->command_response.Get())) {
            return fail("couldn't subscribe to command responses");
        }
        ReadCalibration(*pad);
        if (Stopping(*pad)) {
            return fail({});
        }
        {
            auto handler = MakeTypedEventHandler<GattCharacteristic*, GattValueChangedEventArgs*>(
                [weak](IGattCharacteristic*, IGattValueChangedEventArgs* args) {
                    if (!args) {
                        return;
                    }
                    if (const auto locked = weak.lock()) {
                        ComPtr<IBuffer> buf;
                        if (SUCCEEDED(args->get_CharacteristicValue(buf.Put())) && buf) {
                            const auto span = ViewBuffer(buf.Get());
                            OnInput(*locked, span.data);
                        }
                    }
                });
            EventRegistrationToken token{};
            CheckHr(pad->input->add_ValueChanged(handler.Get(), &token));
            pad->input_revoker = EventRevoker<IGattCharacteristic>{
                pad->input, &IGattCharacteristic::remove_ValueChanged, token};
        }
        if (!EnableNotify(*pad, pad->input.Get())) {
            return fail("couldn't subscribe to input reports");
        }
        if (!SendCommand(*pad, Switch2::BuildSetFeatureMaskCommand(Switch2::FeatureBleDefault,
                                                                   Switch2::Transport::Ble)) ||
            !SendCommand(*pad, Switch2::BuildEnableFeaturesCommand(Switch2::FeatureBleDefault,
                                                                   Switch2::Transport::Ble))) {
            return fail("didn't accept the feature commands");
        }
        {
            auto handler = MakeTypedEventHandler<BluetoothLEDevice*, IInspectable*>(
                [weak](IBluetoothLEDevice* device, IInspectable*) {
                    if (!device) {
                        return;
                    }
                    BluetoothConnectionStatus status{};
                    if (FAILED(device->get_ConnectionStatus(&status)) ||
                        status != BluetoothConnectionStatus_Disconnected) {
                        return;
                    }
                    if (const auto locked = weak.lock()) {
                        locked->lost = true;
                    }
                });
            EventRegistrationToken token{};
            CheckHr(pad->device->add_ConnectionStatusChanged(handler.Get(), &token));
            pad->status_revoker = EventRevoker<IBluetoothLEDevice>{
                pad->device, &IBluetoothLEDevice::remove_ConnectionStatusChanged, token};
        }
        const auto api_info = GetActivationFactory<IApiInformationStatics>(
            RuntimeClass_Windows_Foundation_Metadata_ApiInformation);
        boolean has_preferred_params = FALSE;
        HStringRef type_name{L"Windows.Devices.Bluetooth.BluetoothLEDevice"};
        HStringRef method_name{L"RequestPreferredConnectionParameters"};
        if (SUCCEEDED(api_info->IsMethodPresent(type_name.Get(), method_name.Get(),
                                                &has_preferred_params)) &&
            has_preferred_params) {
            ComPtr<IBluetoothLEDevice6Abi> device6;
            if (SUCCEEDED(pad->device.As(IID_IBluetoothLEDevice6Abi, device6)) && device6) {
                const auto param_statics =
                    GetActivationFactory<IBluetoothLEPreferredConnectionParametersStaticsAbi>(
                        RuntimeClass_PreferredConnectionParameters,
                        IID_IBluetoothLEPreferredConnectionParametersStaticsAbi);
                ComPtr<IBluetoothLEPreferredConnectionParametersAbi> throughput;
                CheckHr(param_statics->get_ThroughputOptimized(throughput.Put()));
                CheckHr(device6->RequestPreferredConnectionParameters(
                    throughput.Get(), pad->connection_request.Put()));
            }
        }
    } catch (const HResultError& error) {
        return fail(error.Message());
    }
    {
        std::scoped_lock lock{pad->mutex};
        pad->last_report = Clock::now();
    }
    LOG_INFO(Input, "Switch 2 controller {} connected over Bluetooth", FormatAddress(address));
    return true;
}

void Service(Pad& pad, Clock::time_point now) {
    {
        std::scoped_lock lock{pad.mutex};
        if (now - pad.last_report > StaleAfter) {
            LOG_WARNING(Input, "Switch 2 controller {} stopped reporting",
                        FormatAddress(pad.address));
            pad.lost = true;
            return;
        }
    }
    if (pad.led_dirty.exchange(false)) {
        SendCommand(pad, Switch2::BuildPlayerLedCommand(pad.player_index, Switch2::Transport::Ble));
    }
    const u32 rumble = pad.rumble;
    if (!pad.vibration || (rumble == 0 && pad.sent_rumble == 0) || now < pad.next_rumble ||
        Stopping(pad)) {
        return;
    }
    const auto packet = Switch2::BuildBleRumblePacket(
        pad.rumble_sequence++, static_cast<u16>(rumble >> 16), static_cast<u16>(rumble));
    Write(pad.vibration.Get(), packet);
    pad.sent_rumble = rumble;
    pad.next_rumble = now + RumbleInterval;
}

void UpdateJoystick(Pad& pad) {
    if (!pad.joystick) {
        return;
    }
    Switch2::InputReport report;
    {
        std::scoped_lock lock{pad.mutex};
        report = pad.report;
        pad.motion_out.clear();
        std::swap(pad.motion, pad.motion_out);
    }
    for (std::size_t i = 0; i < ButtonBindings.size(); ++i) {
        SDL_SetJoystickVirtualButton(pad.joystick, static_cast<int>(i),
                                     (report.buttons & ButtonBindings[i].bits) != 0);
    }
    const auto set_axis = [&](SDL_GamepadAxis axis, s16 value) {
        SDL_SetJoystickVirtualAxis(pad.joystick, axis, value);
    };
    set_axis(SDL_GAMEPAD_AXIS_LEFTX,
             Switch2::MapStickAxis(report.left_stick.x, pad.left_calibration.x, false));
    set_axis(SDL_GAMEPAD_AXIS_LEFTY,
             Switch2::MapStickAxis(report.left_stick.y, pad.left_calibration.y, true));
    set_axis(SDL_GAMEPAD_AXIS_RIGHTX,
             Switch2::MapStickAxis(report.right_stick.x, pad.right_calibration.x, false));
    set_axis(SDL_GAMEPAD_AXIS_RIGHTY,
             Switch2::MapStickAxis(report.right_stick.y, pad.right_calibration.y, true));
    set_axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER,
             (report.buttons & Switch2::ZL) != 0 ? SDL_JOYSTICK_AXIS_MAX : SDL_JOYSTICK_AXIS_MIN);
    set_axis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER,
             (report.buttons & Switch2::ZR) != 0 ? SDL_JOYSTICK_AXIS_MAX : SDL_JOYSTICK_AXIS_MIN);
    for (const auto& event : pad.motion_out) {
        SDL_SendJoystickVirtualSensorData(pad.joystick, SDL_SENSOR_GYRO, event.timestamp_ns,
                                          event.sample.gyro.data(), 3);
        SDL_SendJoystickVirtualSensorData(pad.joystick, SDL_SENSOR_ACCEL, event.timestamp_ns,
                                          event.sample.accel.data(), 3);
    }
}

void AttachJoystick(Pad& pad) {
    u32 button_mask = 0;
    for (const auto& binding : ButtonBindings) {
        button_mask |= 1U << binding.button;
    }
    const std::array<SDL_VirtualJoystickSensorDesc, 2> sensors{{
        {SDL_SENSOR_GYRO, pad.report_rate},
        {SDL_SENSOR_ACCEL, pad.report_rate},
    }};
    SDL_VirtualJoystickDesc desc;
    SDL_INIT_INTERFACE(&desc);
    desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
    desc.vendor_id = Switch2::NintendoVendorId;
    desc.product_id = pad.product->product_id;
    desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
    desc.nbuttons = static_cast<u16>(ButtonBindings.size());
    desc.nsensors = static_cast<u16>(sensors.size());
    desc.button_mask = button_mask;
    desc.axis_mask = (1U << SDL_GAMEPAD_AXIS_COUNT) - 1;
    desc.name = pad.product->name;
    desc.sensors = sensors.data();
    desc.userdata = &pad;
    desc.Update = [](void* userdata) { UpdateJoystick(*static_cast<Pad*>(userdata)); };
    desc.SetPlayerIndex = [](void* userdata, int player_index) {
        auto& self = *static_cast<Pad*>(userdata);
        self.player_index = player_index;
        self.led_dirty = true;
    };
    desc.Rumble = [](void* userdata, Uint16 low_frequency_rumble, Uint16 high_frequency_rumble) {
        static_cast<Pad*>(userdata)->rumble =
            (static_cast<u32>(low_frequency_rumble) << 16) | high_frequency_rumble;
        return true;
    };
    pad.joystick_id = SDL_AttachVirtualJoystick(&desc);
    if (pad.joystick_id == 0) {
        LOG_ERROR(Input, "Switch 2 controller {}: couldn't attach a virtual joystick: {}",
                  FormatAddress(pad.address), SDL_GetError());
        pad.lost = true;
        return;
    }
    pad.joystick = SDL_OpenJoystick(pad.joystick_id);
}

void DetachJoystick(Pad& pad) {
    if (pad.joystick_id == 0) {
        return;
    }
    SDL_CloseJoystick(pad.joystick);
    SDL_DetachVirtualJoystick(pad.joystick_id);
    pad.joystick = nullptr;
    pad.joystick_id = 0;
}

} // Anonymous namespace

struct Switch2Ble::Impl : std::enable_shared_from_this<Impl> {
    struct Offer {
        u64 address;
        const Product* product;
    };

    std::mutex mutex;
    std::condition_variable cv;
    bool stopping{};
    std::vector<std::shared_ptr<Pad>> pads;
    std::shared_ptr<Pad> connecting;
    std::vector<Offer> offers;
    std::vector<std::pair<u64, Clock::time_point>> retry_after;
    std::thread worker;
    std::thread connector;
    EventRevoker<IBluetoothLEAdvertisementWatcher> received_revoker;

    void OnAdvertisement(IBluetoothLEAdvertisementReceivedEventArgs* args) {
        if (!args) {
            return;
        }
        ComPtr<IBluetoothLEAdvertisement> adv;
        if (FAILED(args->get_Advertisement(adv.Put())) || !adv) {
            return;
        }
        ComPtr<IVector<BluetoothLEManufacturerData*>> list;
        if (FAILED(adv->get_ManufacturerData(list.Put())) || !list) {
            return;
        }
        UINT32 count = 0;
        if (FAILED(list->get_Size(&count))) {
            return;
        }
        UINT64 bt_address = 0;
        bool has_address = false;
        for (UINT32 i = 0; i < count; ++i) {
            ComPtr<IBluetoothLEManufacturerData> manufacturer;
            if (FAILED(list->GetAt(i, manufacturer.Put())) || !manufacturer) {
                continue;
            }
            UINT16 company_id = 0;
            if (FAILED(manufacturer->get_CompanyId(&company_id)) ||
                company_id != NintendoCompanyId) {
                continue;
            }
            ComPtr<IBuffer> buf;
            if (FAILED(manufacturer->get_Data(buf.Put())) || !buf) {
                continue;
            }
            const auto view = ViewBuffer(buf.Get());
            const auto data = view.data;
            if (data.size() < 16 || (data[3] | (data[4] << 8)) != Switch2::NintendoVendorId) {
                continue;
            }
            const u16 product_id = static_cast<u16>(data[5] | (data[6] << 8));
            const auto product =
                std::ranges::find(SupportedProducts, product_id, &Product::product_id);
            // A pad paired to a console advertises that host; leave it to the console.
            const bool unpaired = std::all_of(data.begin() + 10, data.begin() + 16,
                                              [](u8 value) { return value == 0; });
            if (product != SupportedProducts.end() && unpaired) {
                if (!has_address) {
                    if (FAILED(args->get_BluetoothAddress(&bt_address))) {
                        return;
                    }
                    has_address = true;
                }
                AddOffer(bt_address, *product);
            }
        }
    }

    void AddOffer(u64 address, const Product& product) {
        std::scoped_lock lock{mutex};
        const auto now = Clock::now();
        std::erase_if(retry_after, [&](const auto& entry) { return entry.second <= now; });
        const auto matches = [&](u64 other) { return other == address; };
        if (stopping ||
            std::ranges::any_of(pads, matches, [](const auto& pad) { return pad->address; }) ||
            std::ranges::any_of(offers, matches, &Offer::address) ||
            std::ranges::any_of(retry_after, matches,
                                [](const auto& entry) { return entry.first; })) {
            return;
        }
        offers.push_back({address, &product});
        cv.notify_all();
    }

    ComPtr<IBluetoothLEAdvertisementWatcher> StartWatcher(bool& logged_unavailable) {
        try {
            const auto adapter_statics = GetActivationFactory<IBluetoothAdapterStatics>(
                RuntimeClass_Windows_Devices_Bluetooth_BluetoothAdapter);
            ComPtr<IAsyncOperation<ABI::Windows::Devices::Bluetooth::BluetoothAdapter*>> adapter_op;
            CheckHr(adapter_statics->GetDefaultAsync(adapter_op.Put()));
            const auto adapter = AwaitObject<IBluetoothAdapter>(adapter_op.Get());
            boolean le_supported = FALSE;
            boolean central_supported = FALSE;
            if (!adapter || FAILED(adapter->get_IsLowEnergySupported(&le_supported)) ||
                FAILED(adapter->get_IsCentralRoleSupported(&central_supported)) || !le_supported ||
                !central_supported) {
                if (!std::exchange(logged_unavailable, true)) {
                    LOG_INFO(Input,
                             "No Bluetooth LE adapter, Switch 2 controllers connect over USB only");
                }
                return {};
            }
            auto watcher = ActivateInstance<IBluetoothLEAdvertisementWatcher>(
                RuntimeClass_Windows_Devices_Bluetooth_Advertisement_BluetoothLEAdvertisementWatcher);
            CheckHr(watcher->put_ScanningMode(BluetoothLEScanningMode_Active));
            auto handler = MakeTypedEventHandler<BluetoothLEAdvertisementWatcher*,
                                                 BluetoothLEAdvertisementReceivedEventArgs*>(
                [weak = weak_from_this()](IBluetoothLEAdvertisementWatcher*,
                                          IBluetoothLEAdvertisementReceivedEventArgs* args) {
                    if (const auto self = weak.lock()) {
                        self->OnAdvertisement(args);
                    }
                });
            EventRegistrationToken token{};
            CheckHr(watcher->add_Received(handler.Get(), &token));
            received_revoker = EventRevoker<IBluetoothLEAdvertisementWatcher>{
                watcher, &IBluetoothLEAdvertisementWatcher::remove_Received, token};
            CheckHr(watcher->Start());
            logged_unavailable = false;
            return watcher;
        } catch (const HResultError& error) {
            received_revoker.RevokeNoThrow();
            if (!std::exchange(logged_unavailable, true)) {
                LOG_WARNING(Input, "Bluetooth LE scanning unavailable: {}", error.Message());
            }
            return {};
        }
    }

    // Connecting blocks for seconds on GATT replies, so it has its own thread and the pads that
    // are already connected keep being serviced.
    void RunConnector() {
        Common::SetCurrentThreadName("Switch2BleConn");
        RoInitGuard ro_init;
        while (true) {
            auto pad = std::make_shared<Pad>();
            {
                std::unique_lock lock{mutex};
                cv.wait(lock, [&] { return stopping || !offers.empty(); });
                if (stopping) {
                    break;
                }
                pad->address = offers.front().address;
                pad->product = offers.front().product;
                connecting = pad;
            }
            const bool connected = Connect(pad);
            std::scoped_lock lock{mutex};
            connecting.reset();
            std::erase_if(offers, [&](const auto& other) { return other.address == pad->address; });
            if (!connected) {
                retry_after.emplace_back(pad->address, Clock::now() + RetryAfter);
            } else if (stopping) {
                ClosePad(*pad);
            } else {
                pads.push_back(std::move(pad));
            }
        }
    }

    void Run() {
        Common::SetCurrentThreadName("Switch2BleWorker");
        RoInitGuard ro_init;
        bool logged_unavailable = false;
        auto watcher = StartWatcher(logged_unavailable);
        constexpr auto NoAdapterRetryInterval = std::chrono::seconds{10};
        auto next_watcher_check =
            Clock::now() + (watcher ? WatcherCheckInterval : NoAdapterRetryInterval);
        while (true) {
            std::vector<std::shared_ptr<Pad>> current;
            {
                std::unique_lock lock{mutex};
                const auto wait_interval =
                    !pads.empty() ? RumbleInterval
                                  : (watcher ? WatcherCheckInterval : NoAdapterRetryInterval);
                cv.wait_for(lock, wait_interval, [&] { return stopping; });
                if (stopping) {
                    break;
                }
                current = pads;
            }
            const auto now = Clock::now();
            for (const auto& pad : current) {
                ServiceOrClose(*pad, now);
            }
            if (now >= next_watcher_check) {
                if (watcher) {
                    RestartWatcher(watcher.Get());
                    next_watcher_check = now + WatcherCheckInterval;
                } else {
                    watcher = StartWatcher(logged_unavailable);
                    next_watcher_check =
                        now + (watcher ? WatcherCheckInterval : NoAdapterRetryInterval);
                }
            }
        }
        if (watcher) {
            received_revoker.RevokeNoThrow();
            (void)watcher->Stop();
            watcher.Reset();
        }
        std::scoped_lock lock{mutex};
        for (const auto& pad : pads) {
            ClosePad(*pad);
            pad->closed = true;
        }
    }

    void ServiceOrClose(Pad& pad, Clock::time_point now) {
        if (!pad.lost) {
            try {
                Service(pad, now);
            } catch (const HResultError& error) {
                LOG_WARNING(Input, "Switch 2 controller {}: {}", FormatAddress(pad.address),
                            error.Message());
                pad.lost = true;
            }
        }
        if (!pad.lost) {
            return;
        }
        ClosePad(pad);
        LOG_INFO(Input, "Switch 2 controller {} disconnected", FormatAddress(pad.address));
        std::scoped_lock lock{mutex};
        pad.closed = true;
    }

    static void RestartWatcher(IBluetoothLEAdvertisementWatcher* watcher) {
        BluetoothLEAdvertisementWatcherStatus status{};
        if (FAILED(watcher->get_Status(&status))) {
            return;
        }
        if (status != BluetoothLEAdvertisementWatcherStatus_Stopped &&
            status != BluetoothLEAdvertisementWatcherStatus_Aborted) {
            return;
        }
        (void)watcher->Start();
    }
};

Switch2Ble::Switch2Ble() : impl{std::make_shared<Impl>()} {
    impl->worker = std::thread([this] { impl->Run(); });
    impl->connector = std::thread([this] { impl->RunConnector(); });
}

Switch2Ble::~Switch2Ble() {
    {
        std::scoped_lock lock{impl->mutex};
        impl->stopping = true;
        if (impl->connecting) {
            Stop(*impl->connecting);
        }
        for (const auto& pad : impl->pads) {
            Stop(*pad);
        }
    }
    impl->cv.notify_all();
    impl->connector.join();
    impl->worker.join();
    for (const auto& pad : impl->pads) {
        DetachJoystick(*pad);
    }
}

void Switch2Ble::Pump() {
    std::vector<std::shared_ptr<Pad>> attach;
    std::vector<std::shared_ptr<Pad>> detach;
    {
        std::scoped_lock lock{impl->mutex};
        for (const auto& pad : impl->pads) {
            if (pad->closed) {
                detach.push_back(pad);
            } else if (pad->ready && !pad->lost && pad->joystick_id == 0) {
                attach.push_back(pad);
            }
        }
        std::erase_if(impl->pads, [](const auto& pad) { return pad->closed; });
    }
    for (const auto& pad : detach) {
        DetachJoystick(*pad);
    }
    for (const auto& pad : attach) {
        AttachJoystick(*pad);
    }
}

} // namespace InputCommon
