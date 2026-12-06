;; Each output is the dot product of one contiguous weight row and the input.
;; Both layer widths in the bundled model are multiples of four float32 lanes.
(module
  (import "env" "memory" (memory 1))
  (func (export "matvec") (param $weights i32) (param $input i32)
        (param $output i32) (param $rows i32) (param $width i32)
    (local $pos i32) (local $end i32) (local $sum v128)
    local.get $input local.get $width i32.const 2 i32.shl i32.add local.set $end
    (loop $row
      local.get $input local.set $pos
      v128.const i32x4 0 0 0 0 local.set $sum
      (loop $columns
        local.get $sum
        local.get $weights v128.load
        local.get $pos v128.load
        f32x4.mul f32x4.add local.set $sum
        local.get $weights i32.const 16 i32.add local.set $weights
        local.get $pos i32.const 16 i32.add local.tee $pos
        local.get $end i32.lt_u br_if $columns)
      local.get $output
      local.get $sum f32x4.extract_lane 0 local.get $sum f32x4.extract_lane 1 f32.add
      local.get $sum f32x4.extract_lane 2 f32.add local.get $sum f32x4.extract_lane 3 f32.add
      f32.store
      local.get $output i32.const 4 i32.add local.set $output
      local.get $rows i32.const 1 i32.sub local.tee $rows br_if $row)))
