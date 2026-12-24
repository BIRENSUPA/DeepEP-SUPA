#include <torch_supa/csrc/core/supa/SUPAContext.h>

#include <memory>

#include "kernels/exception.suh"

namespace deep_ep {

struct EventHandle {
    std::shared_ptr<torch::Event> event;

    EventHandle() {
        event = std::make_shared<torch::Event>(c10::kPrivateUse1);
        event->record(c10::supa::getCurrentSUPAStream());
    }

    explicit EventHandle(const c10::supa::SUPAStream& stream) {
        event = std::make_shared<torch::Event>(c10::kPrivateUse1);
        event->record(stream);
    }

    EventHandle(const EventHandle& other) = default;

    void current_stream_wait() const { c10::supa::getCurrentSUPAStream().unwrap().wait(*event); }
};

torch::Event create_event(const c10::supa::SUPAStream& s) {
    auto event = torch::Event(c10::kPrivateUse1);
    event.record(s);
    return event;
}

void stream_wait(const c10::supa::SUPAStream& s_0, const c10::supa::SUPAStream& s_1) {
    EP_HOST_ASSERT(s_0.id() != s_1.id());
    s_0.unwrap().wait(create_event(s_1));
}

void stream_wait(const c10::supa::SUPAStream& s, const EventHandle& event) {
    s.unwrap().wait(*event.event);
}

}  // namespace deep_ep
