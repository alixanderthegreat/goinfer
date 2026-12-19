- **serve: on a CUDA layer split, the room kept for a vision tower is kept on the first device only.** The tower always loads
  there, but every device kept its size free, so a split that gave a later device more layers could be refused at startup for
  memory nothing would use. A drafter's room is still kept on every device.
