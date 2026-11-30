(function_item
  name: (identifier) @name) @definition.function

(impl_item
  type: (type_identifier) @name) @definition.class

(struct_item
  name: (type_identifier) @name) @definition.type

(enum_item
  name: (type_identifier) @name) @definition.enum

(call_expression
  function: (identifier) @name) @reference.call

(call_expression
  function: (field_expression
    field: (field_identifier) @name)) @reference.call
