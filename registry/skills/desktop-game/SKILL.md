---
name: desktop-game
description: Verify a native desktop game built with SFML, SDL, or Pygame, from executable startup through the first playable interaction.
---
# Verify a desktop game

Use the project's build command. For a new project, record the first successful build in a script or target that preserves the SDK and flags.

For a CMake installation, identify the game target, configure a fresh build directory with the confirmed SDK, build, then run `cmake --install <build-dir> --prefix <staging-dir>`. Use relative install destinations. Verify assets from the intended launch directory. On macOS, use `otool -L` and `otool -l` to inspect the installed executable or diagnose a loader or framework failure. Check that recorded `@rpath` dependencies resolve through installed search paths.

If the project or user supplies a gameplay check, run it after the first change and use its failing observation to choose the next edit. Otherwise, when the game exposes an update function, exercise it with controlled input for enough frames to complete the defining action. In a jumping game, start from a fresh round, observe a landing and the next takeoff, then check that a fall ends the round and restart resets it. When the user reserves playtesting for themselves, verify the requested build and installation and leave the gameplay checks for them.

For a window check, use the Agent prompt's background launch, screenshot and cleanup workflow. During an installation check, launch the installed executable from its expected working directory. If the process exits or capture fails, use the same process ID to inspect its status and logs. Report which interactions and window checks passed.
