#include <memory>
#include <pluginlib/class_loader.hpp>
#include <controller_interface/controller_interface.hpp>

int main() {
  pluginlib::ClassLoader<controller_interface::ControllerInterface> loader(
      "controller_interface", "controller_interface::ControllerInterface");
  auto controller = loader.createSharedInstance("ur_velocity_watchdog/WatchdogVelocityController");
  return controller ? 0 : 1;
}
