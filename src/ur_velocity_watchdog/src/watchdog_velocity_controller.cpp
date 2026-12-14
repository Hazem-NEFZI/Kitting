#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"
#include "realtime_tools/realtime_buffer.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

namespace ur_velocity_watchdog {

class WatchdogVelocityController final : public controller_interface::ControllerInterface {
public:
  controller_interface::CallbackReturn on_init() override {
    try {
      auto node = get_node();
      if (!node->has_parameter("joints")) {
        node->declare_parameter<std::vector<std::string>>("joints", std::vector<std::string>{});
      }
      if (!node->has_parameter("command_timeout")) {
        node->declare_parameter<double>("command_timeout", 0.15);
      }
      if (!node->has_parameter("max_velocity")) {
        node->declare_parameter<double>("max_velocity", 0.10);
      }
    } catch (const std::exception &e) {
      RCLCPP_ERROR(get_node()->get_logger(), "Parameter declaration failed: %s", e.what());
      return controller_interface::CallbackReturn::ERROR;
    }
    return controller_interface::CallbackReturn::SUCCESS;
  }

  controller_interface::InterfaceConfiguration command_interface_configuration() const override {
    controller_interface::InterfaceConfiguration config;
    config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
    for (const auto &joint : joints_) config.names.push_back(joint + "/velocity");
    return config;
  }

  controller_interface::InterfaceConfiguration state_interface_configuration() const override {
    controller_interface::InterfaceConfiguration config;
    config.type = controller_interface::interface_configuration_type::NONE;
    return config;
  }

  controller_interface::CallbackReturn on_configure(
      const rclcpp_lifecycle::State &) override {
    auto node = get_node();
    joints_ = node->get_parameter("joints").as_string_array();
    timeout_ = node->get_parameter("command_timeout").as_double();
    max_velocity_ = node->get_parameter("max_velocity").as_double();
    if (joints_.size() != 6 || std::unordered_set<std::string>(joints_.begin(), joints_.end()).size() != 6 ||
        std::any_of(joints_.begin(), joints_.end(), [](const auto &s) { return s.empty(); }) ||
        !std::isfinite(timeout_) || timeout_ <= 0.0 || timeout_ > 0.25 ||
        !std::isfinite(max_velocity_) || max_velocity_ <= 0.0 || max_velocity_ > 0.20) {
      RCLCPP_ERROR(node->get_logger(), "Expected six unique joints, timeout <=0.25 s, velocity <=0.20 rad/s");
      return controller_interface::CallbackReturn::ERROR;
    }
    subscription_ = node->create_subscription<std_msgs::msg::Float64MultiArray>(
      "~/commands", rclcpp::QoS(1),
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        if (msg->data.size() != 6) return;
        Command command;
        for (size_t i = 0; i < 6; ++i) {
          if (!std::isfinite(msg->data[i]) || std::abs(msg->data[i]) > max_velocity_) return;
          command.velocity[i] = msg->data[i];
        }
        command.stamp = std::chrono::steady_clock::now();
        command.valid = true;
        command_.writeFromNonRT(command);
      });
    return controller_interface::CallbackReturn::SUCCESS;
  }

  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override {
    if (command_interfaces_.size() != 6) return controller_interface::CallbackReturn::ERROR;
    for (size_t i = 0; i < 6; ++i) {
      if (command_interfaces_[i].get_name() != joints_[i] + "/velocity") {
        RCLCPP_ERROR(get_node()->get_logger(), "Velocity interface order differs from configuration");
        return controller_interface::CallbackReturn::ERROR;
      }
      command_interfaces_[i].set_value(0.0);
    }
    command_.writeFromNonRT(Command{});
    return controller_interface::CallbackReturn::SUCCESS;
  }

  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override {
    for (auto &command_interface : command_interfaces_) command_interface.set_value(0.0);
    command_.writeFromNonRT(Command{});
    return controller_interface::CallbackReturn::SUCCESS;
  }

  controller_interface::return_type update(const rclcpp::Time &, const rclcpp::Duration &) override {
    const Command *command = command_.readFromRT();
    const auto age = std::chrono::duration<double>(std::chrono::steady_clock::now() - command->stamp).count();
    const bool fresh = command->valid && age >= 0.0 && age <= timeout_;
    for (size_t i = 0; i < 6; ++i) {
      command_interfaces_[i].set_value(fresh ? command->velocity[i] : 0.0);
    }
    return controller_interface::return_type::OK;
  }

private:
  struct Command {
    std::array<double, 6> velocity{};
    std::chrono::steady_clock::time_point stamp{};
    bool valid = false;
  };
  std::vector<std::string> joints_;
  double timeout_ = 0.15;
  double max_velocity_ = 0.10;
  realtime_tools::RealtimeBuffer<Command> command_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr subscription_;
};

}  // namespace ur_velocity_watchdog

PLUGINLIB_EXPORT_CLASS(ur_velocity_watchdog::WatchdogVelocityController,
                       controller_interface::ControllerInterface)
